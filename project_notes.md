# Project notes

## Goal
Build and evaluate a strategy that switches between a configurable
list of assets, holding at most one asset at a time or holding cash.
Eventually run the strategy through paper trading.

## Current strategy
- Reference price $R$: the previous calendar week's mean minute closing price.
- Sell threshold $U$: $U = R \times e^{\alpha}$.
- Buy threshold $L$: $L = R \times e^{-\beta}$.
- Current selection rule: largest $log(L / price)$.

## Benchmarks
Compare against:
- Holding the initial SPY position and initial cash.
- Holding an initially equal-dollar basket and initial cash.

The basket is not rebalanced. All portfolios start with the same value.

## Split handling
Raw price data is preserved.

Corporate-action records provide the symbol, effective date, and
split factor. The code handles forward and reverse splits without
hard-coded symbols or dates.

We adjust:
- Historical prices into comparable units when calculating references.
- Held share quantities, including benchmark holdings.
- Fixed purchase targets after a split.

A split alone should not create a portfolio gain or loss.

## Current limitations
- Fractional shares created by splits are retained; cash-in-lieu
  payments are not modeled.
- Dividends, mergers, and ticker changes are not yet accounted for.
- The simulation uses only timestamps shared by every selected asset.
- Bid–ask spreads, slippage, and partial fills are not modeled.
- Backtest results are not evidence of live profitability.

## Recent Adds
- Added QQQ to the mix since it has been so popular as a comparision.

## Next steps
- Improve handling of missing timestamps.
- Add paper-trading execution and account reconciliation.
- Run chronological parameter searches and robustness checks.


