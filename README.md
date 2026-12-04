# Monte Carlo Value at Risk

A Python simulation comparing the risk and return of six equity and bond allocations for a $1m portfolio.

## What it does
- Downloads daily adjusted prices for SPY (S&P 500) and AGG (US bonds) from 2010 to 2025
- Estimates mean returns, volatilities and correlation from daily log returns
- Simulates 10,000 one-year paths (252 trading days), using a Cholesky decomposition to keep the two assets correlated
- Calculates 95% Value at Risk, Expected Shortfall and the probability of beating a 3% minimum return for each mix
- Validates the model against historical simulation, reruns it with fat-tailed Student t shocks, and applies three stress scenarios

## Results

| Mix (equity/bonds) | Mean return | 1-year 95% VaR | 1-year 95% ES | P(return ≥ 3%) |
|---|---|---|---|---|
| 100/0 | 15.9% | $145,476 | $201,809 | 72.7% |
| 80/20 | 13.3% | $109,114 | $156,233 | 72.4% |
| 60/40 | 10.7% | $76,590 | $113,169 | 72.1% |
| 40/60 | 8.1% | $48,792 | $75,740 | 70.8% |
| 20/80 | 5.4% | $33,367 | $53,114 | 65.6% |
| 0/100 | 2.8% | $50,209 | $67,721 | 47.4% |

![Distribution of simulated one-year returns](mc_distributions.png)

![100 simulated paths for a 60/40 portfolio](mc_paths.png)

## Key findings
- **Diversification:** a 20/80 mix has a lower VaR than holding only bonds, and a higher return, because the two assets are almost uncorrelated
- **Validation:** simulated one-day VaR for 60/40 ($10,507) is within 8% of historical simulation ($9,760)
- **Fat tails:** Student t shocks raised 99% Expected Shortfall by 25% but VaR by only 5%, so a normal model understates how bad the worst days are
- **Stress testing:** in a 2022-style scenario, where stocks and bonds fell together, every mix lost money and diversification failed

## Limitations
Normally distributed returns, constant volatility and correlation, a single historical window, and no rebalancing or transaction costs. Natural next steps are GARCH volatility, correlation stress testing and backtesting VaR exceptions over time.

## How to run
pip install numpy pandas matplotlib yfinance
python monte_carlo_var.py
