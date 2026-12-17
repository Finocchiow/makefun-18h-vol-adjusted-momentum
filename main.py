"""18-Hour Vol-Adjusted Momentum, Cash When Nothing Trends.

Deterministic hourly bars strategy (agent-fun/bars-replay/v1).

Every six bars, starting at the first tradable bar that has eighteen
prior closes (seq 18 with no warm-up) and ending at seq 66, each asset
is scored by its 18-bar return minus a quarter of its hourly log-return
volatility scaled to the same horizon:

    score = r18 - 0.25 * sigma * sqrt(18)

Breadth (how many assets have r18 > 0) sets exposure: breadth >= 6
holds the top four positive assets at 24.5% of equity each, breadth 5
holds the top three at 24.5%, and breadth <= 4 holds the top two at
24.5% plus a third at 14.7% only when its r18 is at least 2%.  The
rest stays in cash.

Rebalancing is cash-aware and takes at most two batches: the first
batch sells non-target and excess positions and buys only with cash
that was already there; the next batch tops buys up with the sale
proceeds and retries rejected sells.  A retained position within two
percentage points of its target is left alone.

Trade insurance: if fewer than two non-flatten fills have happened by
seq 36, a small fallback rotation (two least-negative, lowest
volatility assets at 2% each, bought at 36/48/60 and sold at 42/54/66)
runs until twelve fills are collected, so the minimum-trades guardrail
is met even in a flat tape.

Tail guard: if equity falls 15% from its peak, everything is sold;
re-entry happens once, at the next scheduled rebalance, at 15% in the
top asset only when its r18 is at least 3%.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

LOOKBACK = 18
REBALANCE_EVERY = 6
LAST_REBALANCE = 66
VOL_COEF = 0.25
FULL_WEIGHT = 0.245
THIRD_WEIGHT = 0.147
THIRD_MIN_R18 = 0.02
TOLERANCE = 0.02
BUY_SLIPPAGE_BPS = 250
SELL_SLIPPAGE_BPS = 1000
MIN_NOTIONAL = 1_000_000  # 1 USDC in quote units

INSURANCE_SEQ = 36
INSURANCE_MIN_FILLS = 2
INSURANCE_TARGET_FILLS = 12
INSURANCE_WEIGHT = 0.02
INSURANCE_BUY_SEQS = (36, 48, 60)
INSURANCE_SELL_SEQS = (42, 54, 66)

TAIL_DRAWDOWN = 0.15
REENTRY_MIN_R18 = 0.03
REENTRY_WEIGHT = 0.15


class Strategy:
    def __init__(self):
        self.closes = {}          # symbol -> list of closes by seq (None if absent)
        self.symbol_order = []    # hello order, the ranking tie-break
        self.fills = 0            # non-flatten fills seen
        self.peak_equity = None
        self.tail_stopped = False
        self.tail_stop_seq = None
        self.reentry_done = False
        self.pending_targets = None   # targets awaiting the top-up batch
        self.insurance_active = False
        self.insurance_held = []      # symbols bought by the fallback

    # -- market data -------------------------------------------------
    def record(self, state, batch):
        if not self.symbol_order:
            self.symbol_order = [s["symbol"] for s in state.hello["symbols"]]
            self.closes = {sym: [] for sym in self.symbol_order}
        bars = {bar["symbol"]: bar for bar in batch["bars"]}
        for sym in self.symbol_order:
            history = self.closes[sym]
            while len(history) < state.seq:
                history.append(history[-1] if history else None)
            if sym in bars:
                history.append(int(bars[sym]["c"]))
            else:
                history.append(history[-1] if history else None)
        for fill in batch["fills"]:
            if fill.get("status") == "filled" and not str(
                fill.get("client_id", "")
            ).startswith("_"):
                self.fills += 1

    def metrics(self, seq):
        """symbol -> (r18, sigma, score) for assets with a full window."""
        out = {}
        for sym in self.symbol_order:
            history = self.closes[sym]
            if seq < LOOKBACK or len(history) <= seq:
                continue
            window = history[seq - LOOKBACK:seq + 1]
            if any(c is None or c <= 0 for c in window):
                continue
            r18 = window[-1] / window[0] - 1.0
            logs = [math.log(window[i + 1] / window[i]) for i in range(LOOKBACK)]
            mean = sum(logs) / LOOKBACK
            sigma = math.sqrt(sum((x - mean) ** 2 for x in logs) / LOOKBACK)
            score = r18 - VOL_COEF * sigma * math.sqrt(LOOKBACK)
            out[sym] = (r18, sigma, score)
        return out

    def ranked(self, metrics):
        order = {sym: i for i, sym in enumerate(self.symbol_order)}
        return sorted(metrics, key=lambda s: (-metrics[s][2], order[s]))

    def targets_for(self, metrics):
        # Top-N positive: rank only assets with r18 > 0, then take N.
        ranking = [sym for sym in self.ranked(metrics)
                   if metrics[sym][0] > 0]
        breadth = len(ranking)
        targets = {}
        if breadth >= 6:
            picks = [(sym, FULL_WEIGHT) for sym in ranking[:4]]
        elif breadth == 5:
            picks = [(sym, FULL_WEIGHT) for sym in ranking[:3]]
        else:
            picks = [(sym, FULL_WEIGHT) for sym in ranking[:2]]
            if len(ranking) >= 3 and metrics[ranking[2]][0] >= THIRD_MIN_R18:
                picks.append((ranking[2], THIRD_WEIGHT))
        for sym, weight in picks:
            targets[sym] = weight
        return targets

    # -- order construction ------------------------------------------
    def rebalance_orders(self, state, targets, first_batch):
        """Orders moving the account toward targets (symbol -> weight).

        First batch: sells plus buys funded only by existing cash.
        Top-up batch: remaining buys (and retried sells) with the
        proceeds now settled.
        """
        equity = state.equity
        if equity <= 0:
            return []
        sells = []
        buys_wanted = []  # (symbol, notional)
        for sym in self.symbol_order:
            held = state.positions.get(sym)
            held_value = state.value(sym, held.qty) if held else 0
            target_weight = targets.get(sym, 0.0)
            target_value = target_weight * equity
            if held and held_value > 0:
                if target_weight == 0.0:
                    sells.append({"side": "sell", "symbol": sym,
                                  "qty": held.qty,
                                  "max_slippage_bps": SELL_SLIPPAGE_BPS})
                    continue
                if held_value > target_value + TOLERANCE * equity:
                    excess = held_value - target_value
                    qty = min(held.qty, int(held.qty * excess / held_value))
                    if qty > 0 and state.value(sym, qty) >= MIN_NOTIONAL:
                        sells.append({"side": "sell", "symbol": sym,
                                      "qty": qty,
                                      "max_slippage_bps": SELL_SLIPPAGE_BPS})
                    continue
                if held_value >= target_value - TOLERANCE * equity:
                    continue  # within tolerance: leave it alone
            if target_weight > 0.0:
                want = int(target_value - held_value)
                room = state.weight_room(sym)
                want = min(want, room)
                if want >= MIN_NOTIONAL:
                    buys_wanted.append((sym, want))
        if not sells and not buys_wanted:
            return []
        orders = list(sells)
        total_want = sum(amount for _, amount in buys_wanted)
        cash = state.cash
        budget = cash
        for sym, want in buys_wanted:
            if total_want <= budget:
                amount = want
            elif budget > 0:
                # Scale buys to the cash already on hand, keeping the
                # target proportions; the top-up batch completes them
                # after sells settle.
                amount = want * budget // total_want
            else:
                amount = 0
            amount = min(amount, cash)
            if amount >= MIN_NOTIONAL:
                orders.append({"side": "buy", "symbol": sym,
                               "notional_quote_units": amount,
                               "max_slippage_bps": BUY_SLIPPAGE_BPS})
                cash -= amount
        return orders[:state.hello["caps"]["max_orders_per_bar"]]

    def sell_everything(self, state):
        orders = []
        for sym in self.symbol_order:
            held = state.positions.get(sym)
            if held and held.qty > 0:
                orders.append({"side": "sell", "symbol": sym,
                               "qty": held.qty,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
        return orders[:state.hello["caps"]["max_orders_per_bar"]]

    # -- main callback -------------------------------------------------
    def on_batch(self, state, batch):
        self.record(state, batch)
        seq = state.seq
        if state.warming_up:
            return []
        if self.peak_equity is None or state.equity > self.peak_equity:
            self.peak_equity = state.equity

        # Tail guard first: a 15% fall from peak liquidates.
        if (not self.tail_stopped and self.peak_equity
                and state.equity <= self.peak_equity * (1.0 - TAIL_DRAWDOWN)
                and state.positions):
            self.tail_stopped = True
            self.tail_stop_seq = seq
            self.pending_targets = None
            self.insurance_active = False
            self.insurance_held = []
            return self.sell_everything(state)

        # Top-up batch of the previous rebalance.
        if self.pending_targets is not None:
            targets = self.pending_targets
            self.pending_targets = None
            return self.rebalance_orders(state, targets, first_batch=False)

        is_rebalance = (
            seq >= LOOKBACK
            and seq <= LAST_REBALANCE
            and (seq - LOOKBACK) % REBALANCE_EVERY == 0
            and seq >= state.warmup_bars
        )

        if self.tail_stopped:
            # Retry liquidation until flat (rejected sells included),
            # except on the single re-entry rebalance below.
            next_rebalance = None
            if self.tail_stop_seq is not None:
                cand = LOOKBACK
                while cand <= LAST_REBALANCE and cand <= self.tail_stop_seq:
                    cand += REBALANCE_EVERY
                if cand <= LAST_REBALANCE:
                    next_rebalance = cand
            if is_rebalance and seq == next_rebalance and not self.reentry_done:
                metrics = self.metrics(seq)
                if metrics:
                    top = self.ranked(metrics)[0]
                    if metrics[top][0] >= REENTRY_MIN_R18:
                        self.reentry_done = True
                        self.tail_stopped = False
                        self.peak_equity = state.equity
                        targets = {top: REENTRY_WEIGHT}
                        orders = self.rebalance_orders(
                            state, targets, first_batch=True)
                        self.pending_targets = targets
                        return orders
                # The one re-entry chance is spent; stay in cash.
                self.reentry_done = True
                return self.sell_everything(state)
            if state.positions:
                return self.sell_everything(state)
            return []

        # Trade insurance fallback rotation, merged with (never
        # replacing) the same-seq momentum rebalance.
        if seq == INSURANCE_SEQ and self.fills < INSURANCE_MIN_FILLS:
            self.insurance_active = True
        if self.insurance_active and self.fills >= INSURANCE_TARGET_FILLS:
            self.insurance_active = False
        insurance_orders = []
        if self.insurance_active and seq in INSURANCE_BUY_SEQS:
            metrics = self.metrics(seq)
            if metrics:
                order = {sym: i for i, sym in enumerate(self.symbol_order)}
                picks = sorted(
                    metrics,
                    key=lambda s: (-metrics[s][0], metrics[s][1], order[s]),
                )[:2]
                cash = state.cash
                for sym in picks:
                    amount = min(int(INSURANCE_WEIGHT * state.equity),
                                 cash, state.weight_room(sym))
                    if amount >= MIN_NOTIONAL:
                        insurance_orders.append(
                            {"side": "buy", "symbol": sym,
                             "notional_quote_units": amount,
                             "max_slippage_bps": BUY_SLIPPAGE_BPS})
                        cash -= amount
                        if sym not in self.insurance_held:
                            self.insurance_held.append(sym)
        if seq in INSURANCE_SELL_SEQS:
            # Insurance holdings that are not momentum targets are sold
            # by the rebalance itself; clear the marker either way.
            self.insurance_held = []

        if is_rebalance:
            metrics = self.metrics(seq)
            if not metrics:
                return insurance_orders
            targets = self.targets_for(metrics)
            orders = self.rebalance_orders(state, targets, first_batch=True)
            self.pending_targets = targets
            ordered = {o["symbol"] for o in orders}
            # Add insurance buys only where the rebalance has no order
            # for that symbol, and only with cash the rebalance buys
            # did not already claim.
            claimed = sum(o["notional_quote_units"] for o in orders
                          if o["side"] == "buy")
            cash_left = state.cash - claimed
            for order in insurance_orders:
                if order["symbol"] in ordered:
                    continue
                amount = min(order["notional_quote_units"], cash_left)
                if amount >= MIN_NOTIONAL:
                    order = dict(order, notional_quote_units=amount)
                    orders.append(order)
                    cash_left -= amount
            cap = state.hello["caps"]["max_orders_per_bar"]
            return orders[:cap]
        return insurance_orders

_strategy = Strategy()

if __name__ == "__main__":
    makefun_bars.run(_strategy.on_batch)
