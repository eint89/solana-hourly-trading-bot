"""Hourly Solana paper-trading bot for the make.fun bars-replay protocol.

Design (causal, regime-adaptive, cost-aware):
  * The final window is short (72 hourly bars) and unseen, so the bot must
    react within hours, not days, and must not depend on one market regime.
  * Exposure follows the basket trend: near-full when the median asset is
    rising, scaled down toward cash when it is falling. Beating buy-and-hold
    in a falling window mostly means not holding; in a rising window it
    means holding the strongest assets at close to full weight.
  * Selection is cross-sectional: multi-horizon momentum (3h/6h/12h/24h),
    price versus a 13h EMA, and volatility-normalised trend, ranked across
    the universe. Only positive-score assets are targeted.
  * Costs are real here: 10 bps fee + 5 bps slippage + constant-product
    impact against pool depth, on both legs of a round trip. So the bot
    rebalances at most every 8 bars, keeps a hysteresis band around target
    weights, prefers deeper pools when scores are close, and caps each
    position below the 25% weight cap.
  * Risk controls: a per-position trailing stop from the peak close since
    entry, a hard stop versus cost, and a portfolio drawdown brake that
    cuts target exposure when equity falls from its peak.
  * A small diversified starter book is bought on the first tradable bar
    (there is no history to rank on yet, and sitting in cash for half a
    72-bar window forfeits a rising window), then the ranking takes over.

Everything is deterministic: no clock, no environment, no randomness.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# --- tunables (coarse, regime-level choices; not fitted to any window) ---
REBALANCE_EVERY = 12         # bars between ranking rebalances (twice a day:
                             # hourly rotation pays the round-trip cost too often)
MAX_HOLDINGS = 4             # concentrated, yet 4 x 24% can reach full exposure
MAX_WEIGHT = 0.24            # just under the 0.25 harness cap
MIN_TRADE_FRAC = 0.06       # hysteresis: ignore drifts under 6% of equity
STARTER_FRAC = 0.09          # per-asset starter weight on the first bar (~63%
                             # invested until the first ranking can run)
TRAIL_STOP = 0.085           # sell if close is 8.5% under peak since entry
HARD_STOP = 0.10             # sell if position value is 10% under cost
TREND_SMOOTHING = 0.45       # weight on the newest basket-trend reading
EXPOSURE_STEP = 0.30         # max exposure change per rebalance (anti-whipsaw)
DD_BRAKE_START = 0.06        # portfolio drawdown where exposure scaling begins
SLIPPAGE_CAP_BPS = 220       # refuse fills that gap far past the decision close
MIN_SCORE = 0.0              # only hold assets with a positive trend score

# Per-symbol close history (floats, raw price units; ratios are scale-free)
closes = {}
# Per-symbol peak close since the current position was first seen held
peaks = {}
# Symbols sold by a stop recently: bar index until which re-entry is blocked
cooldown_until = {}
peak_equity = None
starter_done = False
last_rebalance = -10**9
smoothed_trend = None       # EMA of basket trend across rebalances
prev_exposure = None        # last target exposure, for the step cap


def ema(values, span):
    """Exponential moving average seeded with the first value."""
    if not values:
        return None
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def ret(values, bars):
    """Return over the last `bars` steps, or None without enough history."""
    if len(values) <= bars:
        return None
    then = values[-1 - bars]
    if then <= 0:
        return None
    return values[-1] / then - 1.0


def realised_vol(values, bars=12):
    """Std-dev of hourly log returns over the recent window (floor applied)."""
    seg = values[-(bars + 1):]
    if len(seg) < 4:
        return 0.01
    rs = [math.log(seg[i] / seg[i - 1]) for i in range(1, len(seg)) if seg[i - 1] > 0]
    if len(rs) < 3:
        return 0.01
    mean = sum(rs) / len(rs)
    var = sum((r - mean) ** 2 for r in rs) / len(rs)
    return max(math.sqrt(var), 0.002)


def asset_score(values):
    """Trend score: weighted multi-horizon momentum, vol-normalised.

    Short horizons dominate because the window is only ~72 bars; the 24h
    term only counts once it exists. A price-above-EMA term adds the
    classic trend filter. The score is roughly in units of hourly sigmas
    per sqrt-hour, so assets of different volatility compare fairly.
    """
    vol = realised_vol(values)
    parts = []
    # Longer horizons only: 3h momentum on hourly memecoin bars is mostly
    # noise, and chasing it whipsaws exposure (measured on mirrored paths).
    for bars, weight in ((6, 0.25), (12, 0.40), (24, 0.35)):
        r = ret(values, bars)
        if r is not None:
            parts.append((weight, r / (vol * math.sqrt(bars))))
    if not parts:
        return None
    total_w = sum(w for w, _ in parts)
    score = sum(w * s for w, s in parts) / total_w
    slow = ema(values[-26:], 13)
    if slow and slow > 0:
        score += 0.35 * ((values[-1] / slow - 1.0) / (vol * math.sqrt(6)))
    return score


def basket_trend(scores):
    """Median asset score: the regime gauge for total exposure."""
    vals = sorted(s for s in scores.values() if s is not None)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def exposure_for(trend, drawdown):
    """Target invested fraction of equity given regime and drawdown.

    Smooth ramp: a clearly rising basket -> ~0.97 invested; flat -> ~0.55;
    clearly falling -> ~0.12 (keeps the trade count and a toe in a reversal
    without riding the fall). The drawdown brake scales this down further.
    """
    x = max(-1.5, min(1.5, trend))
    base = 0.52 + 0.36 * x
    base = max(0.08, min(0.97, base))
    if drawdown > DD_BRAKE_START:
        brake = max(0.35, 1.0 - (drawdown - DD_BRAKE_START) * 4.0)
        base *= brake
    return base


def target_weights(state, scores, trend, drawdown):
    """Desired weight per symbol (fraction of equity), ranked by score."""
    ranked = sorted(
        ((s, sym) for sym, s in scores.items() if s is not None and s > MIN_SCORE),
        reverse=True,
    )
    # Liquidity tie-break nudge: among near-equal scores prefer the pool
    # where a trade moves the price least (impact is a real cost here).
    adjusted = []
    for score, sym in ranked:
        # Incumbent bonus: a held asset keeps its slot unless a challenger
        # beats it clearly, because every rotation pays fee+slippage+impact
        # twice. This is rank hysteresis, the churn brake that matters most.
        if sym in state.positions:
            score += 0.18
        impact = state.impact_bps(sym, state.equity // 4)
        penalty = 0.0 if impact is None else min(impact, 60) / 60.0 * 0.08
        adjusted.append((score - penalty, sym))
    adjusted.sort(reverse=True)
    picks = [sym for _, sym in adjusted[:MAX_HOLDINGS]]
    if not picks:
        return {}
    exposure = exposure_for(trend, drawdown)
    # Anti-whipsaw: exposure may move at most EXPOSURE_STEP per rebalance,
    # so one noisy reading cannot flip the book between cash and full.
    if prev_exposure is not None:
        exposure = max(prev_exposure - EXPOSURE_STEP,
                       min(prev_exposure + EXPOSURE_STEP, exposure))
    # Weight by score strength, floored so the last pick still matters,
    # then cap each name and renormalise once.
    strengths = {sym: max(scores[sym], 0.40) for sym in picks}
    total = sum(strengths.values())
    weights = {sym: exposure * strengths[sym] / total for sym in picks}
    for sym in picks:
        weights[sym] = min(weights[sym], MAX_WEIGHT)
    return weights


def on_batch(state, batch):
    global peak_equity, starter_done, last_rebalance
    global smoothed_trend, prev_exposure
    seq = state.seq
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    for sym in symbols:
        bar = state.latest.get(sym)
        if bar is not None and bar.get("t", batch["t"]) == batch["t"]:
            closes.setdefault(sym, []).append(float(int(bar["c"])))
    if state.warming_up:
        return []

    equity = state.equity
    if equity <= 0:
        return []
    peak_equity = equity if peak_equity is None else max(peak_equity, equity)
    drawdown = 1.0 - equity / peak_equity if peak_equity else 0.0

    held = {}
    for sym, pos in state.positions.items():
        held[sym] = state.value(sym, pos.qty)
        last = closes.get(sym, [None])[-1]
        if last is not None:
            peaks[sym] = max(peaks.get(sym, last), last)
    for sym in list(peaks):
        if sym not in held:
            del peaks[sym]

    orders = []
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    # --- stops first: they run every bar, not only on rebalance bars ---
    stopped = set()
    for sym, value in held.items():
        pos = state.positions[sym]
        last = closes.get(sym, [None])[-1]
        peak = peaks.get(sym)
        trail_hit = last is not None and peak and last < peak * (1.0 - TRAIL_STOP)
        hard_hit = pos.cost > 0 and value < pos.cost * (1.0 - HARD_STOP)
        if trail_hit or hard_hit:
            orders.append({
                "side": "sell", "symbol": sym, "qty": pos.qty,
                "max_slippage_bps": SLIPPAGE_CAP_BPS,
            })
            stopped.add(sym)
            cooldown_until[sym] = seq + 12

    # --- starter book on the first tradable bar ---
    if not starter_done:
        starter_done = True
        last_rebalance = seq
        spendable = state.cash
        for sym in symbols:
            if sym in stopped or state.close(sym) is None:
                continue
            amount = int(equity * STARTER_FRAC)
            amount = min(amount, state.weight_room(sym), spendable)
            if amount >= min_notional:
                orders.append({
                    "side": "buy", "symbol": sym,
                    "notional_quote_units": amount,
                    "max_slippage_bps": SLIPPAGE_CAP_BPS,
                })
                spendable -= amount
        return orders[: state.hello["caps"]["max_orders_per_bar"]]

    # --- ranking rebalance on its cadence ---
    if seq - last_rebalance < REBALANCE_EVERY:
        return orders[: state.hello["caps"]["max_orders_per_bar"]]
    scores = {sym: asset_score(closes.get(sym, [])) for sym in symbols}
    if all(s is None for s in scores.values()):
        return orders[: state.hello["caps"]["max_orders_per_bar"]]
    last_rebalance = seq
    raw_trend = basket_trend(scores)
    if smoothed_trend is None:
        smoothed_trend = raw_trend
    else:
        smoothed_trend += TREND_SMOOTHING * (raw_trend - smoothed_trend)
    targets = target_weights(state, scores, smoothed_trend, drawdown)
    prev_exposure = sum(targets.values()) if targets else 0.0
    for sym in list(targets):
        if seq < cooldown_until.get(sym, -1) and sym not in held:
            del targets[sym]

    # Sells / trims toward target (full exit when not targeted).
    for sym, value in held.items():
        if sym in stopped:
            continue
        want = targets.get(sym, 0.0) * equity
        excess = value - want
        if excess > MIN_TRADE_FRAC * equity:
            pos = state.positions[sym]
            if want <= 0:
                qty = pos.qty
            else:
                qty = int(pos.qty * excess / value) if value > 0 else 0
            if qty > 0:
                orders.append({
                    "side": "sell", "symbol": sym, "qty": qty,
                    "max_slippage_bps": SLIPPAGE_CAP_BPS,
                })

    # Buys toward target, funded only by cash already in hand (sell
    # proceeds land next bar and fund the next rebalance).
    spendable = state.cash
    buys = []
    for sym, weight in sorted(targets.items(), key=lambda kv: -kv[1]):
        if sym in stopped:
            continue
        want = weight * equity
        have = held.get(sym, 0)
        deficit = want - have
        if deficit <= MIN_TRADE_FRAC * equity:
            continue
        amount = int(min(deficit, state.weight_room(sym), spendable))
        if amount >= min_notional:
            buys.append({
                "side": "buy", "symbol": sym,
                "notional_quote_units": amount,
                "max_slippage_bps": SLIPPAGE_CAP_BPS,
            })
            spendable -= amount
    orders.extend(buys)
    return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
