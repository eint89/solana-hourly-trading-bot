# Hourly Solana Trading Bot

[![make.fun bounty](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b)
[![rank](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/eint89/solana-hourly-trading-bot/rank.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b)
[![reward](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/eint89/solana-hourly-trading-bot/reward.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b)

An entry for the [Hourly Solana Trading Bot Sprint](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b) on [make.fun](https://make.fun): a paper-trading bot that trades $10,000 across seven Solana assets on hourly bars under the `agent-fun/bars-replay/v1` protocol.

## Strategy

- **Regime-adaptive exposure**: total invested fraction follows the median asset's trend score (smoothed, with a per-rebalance step cap against whipsaw) — near-full in a rising basket, mostly cash in a falling one.
- **Cross-sectional selection**: assets are ranked by volatility-normalised multi-horizon momentum (6h/12h/24h) plus a price-vs-EMA trend term; the top four positive-score assets are held, with an incumbent bonus so rotation only happens when a challenger wins clearly.
- **Cost awareness**: rebalancing twice a day, a 6%-of-equity hysteresis band, and a liquidity penalty from pool depth, because every round trip pays fee + slippage + constant-product impact twice.
- **Risk controls**: per-position trailing and hard stops, a portfolio drawdown brake, and position caps just under the harness weight limit.
- A diversified starter book is bought on the first bar so a rising window is not missed while history accumulates.

Deterministic, standard-library Python 3.13, no network, no clock, no randomness. `vendor/makefun_bars.py` is the kit SDK shim, vendored verbatim.
