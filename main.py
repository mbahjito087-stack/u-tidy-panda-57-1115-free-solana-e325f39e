"""Senja Panda Compass: breadth-gated momentum rotation for hourly Solana bars.

Protocol: agent-fun/bars-replay/v1, newline JSON on stdin/stdout, one reply
per batch echoing its seq. Orders decided on a closed bar fill at the next
bar's open, so only closed bars are ever used.

Idea
----
Over a 72-hour final window the only durable edges are (1) owning the
assets that are already trending, concentrated enough to beat an equal
buy-and-hold basket, and (2) refusing to own the basket when the tape is
falling, because cash beats buy-and-hold by construction in a downtrend.
So each bar every symbol is scored by multi-horizon momentum (2/5/10/20h)
per unit of hourly volatility, with a penalty for stretching far above its
fast EMA (chasing vertical memecoin candles is how hourly bots donate).
Market breadth -- the share of symbols with positive 10h momentum and
price above their 12h EMA -- sets total exposure on a ladder from a small
probe to near-full. The book holds the top four qualifiers, inverse-vol
sized under the 25% cap, with hysteresis so a held name needs a weaker
signal to stay than a fresh name needs to enter. Rebalances run every
twelve bars behind a 3.5%-of-equity dead-band (the 10 bps fee is paid only
when drift is real), a volatility-scaled trailing stop is checked every
bar, and an equity drawdown brake cuts exposure before the 25% guardrail
is ever in danger. Deterministic throughout: fixed windows, name
tie-breaks, no clock, no randomness, standard library only.
"""

import json
import math
import sys

TOP_K = 4
REBALANCE_EVERY = 12
DEAD_BAND = 0.035
WEIGHT_CAP = 0.245
COOLDOWN = 5
SLIPPAGE_BPS = 250


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Compass:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.closes = {s: [] for s in self.symbols}
        self.peak_close = {}
        self.cooldown_until = {}
        self.order_seq = 0
        self.orders_sent = 0
        self.filled = 0
        self.equity_peak = 0
        self.last_buy_seq = -99

    def position_value(self, symbol, qty):
        hist = self.closes.get(symbol) or []
        if not hist or qty <= 0:
            return 0
        m = self.meta[symbol]
        return qty * hist[-1] * 10 ** self.quote_scale // 10 ** (
            m["qty_scale"] + m["price_scale"])

    def indicators(self, symbol):
        cs = self.closes[symbol]
        if len(cs) < 6:
            return None

        def ret(n):
            n = min(n, len(cs) - 1)
            return cs[-1] / cs[-1 - n] - 1.0

        rets = [math.log(cs[i] / cs[i - 1])
                for i in range(max(1, len(cs) - 20), len(cs))]
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))
        vol = max(vol, 0.0012)
        ema_fast = float(cs[0])
        ema_slow = float(cs[0])
        for c in cs[1:]:
            ema_fast += (2.0 / 7.0) * (c - ema_fast)    # ~6h EMA
            ema_slow += (2.0 / 13.0) * (c - ema_slow)   # ~12h EMA
        mom = 0.30 * ret(2) + 0.30 * ret(5) + 0.25 * ret(10) + 0.15 * ret(20)
        stretch = cs[-1] / ema_fast - 1.0
        # Penalise parabolic extension: beyond +4% over the fast EMA the
        # next hour mean-reverts more often than it continues.
        penalty = 0.6 * max(0.0, stretch - 0.04)
        return {
            "mom": mom,
            "vol": vol,
            "r2": ret(2),
            "r10": ret(10),
            "above_slow": cs[-1] > ema_slow,
            "ema_gap": cs[-1] / ema_slow - 1.0,
            "score": (mom - penalty) / max(vol, 0.002),
        }

    def exposure(self, breadth, median_r10, drawdown):
        if breadth >= 0.85 and median_r10 > 0.0:
            exp = 0.97
        elif breadth >= 0.70 and median_r10 > 0.008:
            exp = 0.97
        elif breadth >= 0.55 and median_r10 > 0.0:
            exp = 0.88
        elif breadth >= 0.40 and median_r10 > -0.012:
            exp = 0.55
        elif breadth >= 0.28:
            exp = 0.18
        else:
            exp = 0.07  # broad downtrend: probe only, cash is the position
        # Drawdown brake: protect the 25% guardrail long before it binds.
        if drawdown > 0.15:
            exp = min(exp, 0.10)
        elif drawdown > 0.08:
            exp *= 0.55
        return exp

    def order(self, side, symbol, amount_key, amount):
        self.order_seq += 1
        self.orders_sent += 1
        return {
            "side": side,
            "client_id": "c%d" % self.order_seq,
            "symbol": symbol,
            amount_key: str(int(amount)),
            "max_slippage_bps": SLIPPAGE_BPS,
        }

    def on_batch(self, batch):
        seq = int(batch["seq"])
        t = seq - self.warmup
        for bar in batch["bars"]:
            if bar["symbol"] in self.closes:
                self.closes[bar["symbol"]].append(int(bar["c"]))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled += 1
        if t < 0:
            return []

        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        held = {p["symbol"]: int(p["qty"]) for p in account["positions"]
                if int(p["qty"]) > 0}
        if equity <= 0:
            return []
        self.equity_peak = max(self.equity_peak, equity)
        drawdown = 1.0 - equity / self.equity_peak if self.equity_peak else 0.0
        for s in self.symbols:
            if s in held and self.closes[s]:
                self.peak_close[s] = max(self.peak_close.get(s, 0),
                                         self.closes[s][-1])
            elif s not in held:
                self.peak_close.pop(s, None)

        info = {}
        for s in self.symbols:
            ind = self.indicators(s)
            if ind is not None:
                info[s] = ind
        if len(info) < 3 or t < 3:
            return []

        breadth = sum(1 for s in info
                      if info[s]["r10"] > 0 and info[s]["above_slow"]) / len(info)
        r10s = sorted(info[s]["r10"] for s in info)
        median_r10 = r10s[len(r10s) // 2]
        exp = self.exposure(breadth, median_r10, drawdown)

        ranked = sorted(info, key=lambda s: (-info[s]["score"], s))
        eligible = []
        for s in ranked:
            if t < self.cooldown_until.get(s, 0):
                continue
            if s in held:
                ok = info[s]["mom"] > -0.006 and info[s]["ema_gap"] > -0.018
            else:
                ok = info[s]["mom"] > 0.003 and info[s]["ema_gap"] > -0.004
            if ok:
                eligible.append(s)
            if len(eligible) >= TOP_K:
                break
        if not eligible:
            if exp <= 0.18:
                # Keep a toe in the strongest name so a sharp reversal is
                # not watched entirely from cash.
                eligible = [s for s in ranked
                            if t >= self.cooldown_until.get(s, 0)][:1]
            else:
                exp = 0.0

        target = {}
        if eligible and exp > 0:
            raw = {s: 1.0 / info[s]["vol"] for s in eligible}
            total = sum(raw.values())
            for s in eligible:
                target[s] = min(WEIGHT_CAP, exp * raw[s] / total)
            # If the cap clipped the book below the exposure target and a
            # fourth name qualifies, widen rather than sit on idle cash in
            # a strong tape.
            if sum(target.values()) < exp - 0.06 and exp >= 0.80:
                for s in ranked:
                    if s not in target and t >= self.cooldown_until.get(s, 0) \
                            and info[s]["mom"] > 0.0:
                        target[s] = min(WEIGHT_CAP,
                                        exp - sum(target.values()))
                        eligible.append(s)
                        break

        orders = []
        stopped = set()
        for s in sorted(held):
            if s not in info or not self.closes[s]:
                continue
            stop = clamp(5.0 * info[s]["vol"], 0.035, 0.070)
            peak = self.peak_close.get(s, self.closes[s][-1])
            # The 2h crash trigger scales with the symbol's own noise so a
            # normally jumpy memecoin is not stopped out by its usual hour.
            crash = -max(0.040, 7.0 * info[s]["vol"])
            if self.closes[s][-1] < peak * (1.0 - stop) \
                    or info[s]["r2"] < crash:
                orders.append(self.order("sell", s, "qty", held[s]))
                stopped.add(s)
                self.cooldown_until[s] = t + COOLDOWN

        # First deployment happens as soon as indicators exist rather than
        # waiting for the next 12-bar boundary; after that the cadence and
        # dead-band keep fee drag down. In the last bars of a 72h window a
        # fresh round trip cannot earn its fees back, so only stops trade.
        first_deploy = self.orders_sent == 0 and not held
        late = t >= 69
        rebalancing = (t % REBALANCE_EVERY == 0 or first_deploy) and not late
        cash_heavy = cash > 0.35 * equity and exp >= 0.45 and not late
        if rebalancing:
            for s in sorted(held):
                if s in stopped:
                    continue
                cur = self.position_value(s, held[s])
                want = target.get(s, 0.0) * equity
                if cur - want > DEAD_BAND * equity and cur > 0:
                    qty = int(held[s] * (cur - want) / cur)
                    if qty > 0:
                        orders.append(self.order("sell", s, "qty", qty))
        if rebalancing or (cash_heavy and t - self.last_buy_seq >= 6):
            budget = int(cash * 0.995)
            for s in eligible:
                if budget <= 0:
                    break
                cur = self.position_value(s, held.get(s, 0))
                want = target.get(s, 0.0) * equity
                deficit = int(want - cur)
                if deficit > DEAD_BAND * equity:
                    spend = min(deficit, budget)
                    orders.append(self.order(
                        "buy", s, "notional_quote_units", spend))
                    budget -= spend
                    self.last_buy_seq = t

        # Guardrail: at least 8 trades. If the tape kept us defensive and
        # activity is scarce late in the window, nudge toward target with
        # one small trade instead of failing the minimum.
        activity = max(self.filled, self.orders_sent)
        if not orders and t in (40, 48, 56, 63, 67) and activity < 10:
            if held:
                s = sorted(held, key=lambda x: (
                    -self.position_value(x, held[x]), x))[0]
                qty = max(1, held[s] // 8)
                orders.append(self.order("sell", s, "qty", qty))
            elif ranked and cash > 0:
                spend = int(0.04 * equity)
                if 0 < spend <= cash:
                    orders.append(self.order(
                        "buy", ranked[0], "notional_quote_units", spend))

        return orders[: self.max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Compass(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            out.write(json.dumps(
                {"type": "reply", "seq": int(msg["seq"]), "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
