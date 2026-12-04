"""
Monte Carlo simulation of an equity and bond portfolio.

What it does
1. Downloads daily prices for an equity fund and a bond fund (or uses
   fallback assumptions if the download fails).
2. Estimates the average daily return, volatility and correlation.
3. Simulates 10,000 possible years of daily returns, keeping the two
   assets correlated.
4. For several equity/bond mixes, works out the 95% Value at Risk,
   Expected Shortfall and the chance of beating a minimum return.
5. Repeats with fat tailed returns and a few stress scenarios.
6. Saves charts and a results table to the same folder as this file.

Run it from Terminal with:   python monte_carlo_var.py
"""

# ---------------------------------------------------------------
# 0. IMPORTS (bring in the libraries we installed with pip)
# ---------------------------------------------------------------
from pathlib import Path

import numpy as np                  # fast maths on arrays of numbers
import pandas as pd                 # tables of data (DataFrames)
import matplotlib.pyplot as plt     # charts

# ---------------------------------------------------------------
# 1. SETTINGS (change these and re-run to experiment)
# ---------------------------------------------------------------
EQUITY_TICKER = "SPY"        # S&P 500 equity fund
BOND_TICKER = "AGG"          # US investment grade bond fund
START_DATE = "2010-01-01"
END_DATE = "2025-12-31"

N_SIMULATIONS = 10_000       # number of simulated years (paths)
HORIZON_DAYS = 252           # trading days in a year
INITIAL_VALUE = 1_000_000    # starting portfolio value in dollars
CONFIDENCE = 0.95            # VaR confidence level
MIN_ACCEPTABLE_RETURN = 0.03 # 3% minimum acceptable annual return
EQUITY_WEIGHTS = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]   # share in equities
SEED = 42                    # makes the random numbers repeatable

# Used only if the download fails (annual figures)
FALLBACK_MEAN = np.array([0.07, 0.03])      # equity 7%, bonds 3%
FALLBACK_VOL = np.array([0.16, 0.06])       # equity 16%, bonds 6%
FALLBACK_CORR = 0.10

OUTPUT_DIR = Path(__file__).resolve().parent   # folder this file is in


# ---------------------------------------------------------------
# 2. DATA
# ---------------------------------------------------------------
def load_log_returns():
    """Download prices and return a DataFrame of daily log returns,
    or None if the download does not work."""
    try:
        import yfinance as yf
        data = yf.download(
            [EQUITY_TICKER, BOND_TICKER],
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,     # adjust for dividends and splits
            progress=False,
        )
        prices = data["Close"][[EQUITY_TICKER, BOND_TICKER]].dropna()
        if len(prices) < 500:
            raise ValueError("not enough price history downloaded")
        log_returns = np.log(prices / prices.shift(1)).dropna()
        print(f"Downloaded {len(prices):,} days of prices "
              f"from {prices.index[0].date()} to {prices.index[-1].date()}.")
        return log_returns
    except Exception as error:
        print(f"Download failed ({error}). Using fallback assumptions.")
        return None


def estimate_parameters(log_returns):
    """Return daily mean vector and daily covariance matrix."""
    if log_returns is not None:
        mean_daily = log_returns.mean().to_numpy()
        cov_daily = log_returns.cov().to_numpy()
    else:
        mean_daily = FALLBACK_MEAN / HORIZON_DAYS
        vol_daily = FALLBACK_VOL / np.sqrt(HORIZON_DAYS)
        corr = np.array([[1.0, FALLBACK_CORR], [FALLBACK_CORR, 1.0]])
        cov_daily = np.outer(vol_daily, vol_daily) * corr
    return mean_daily, cov_daily


# ---------------------------------------------------------------
# 3. SIMULATION
# ---------------------------------------------------------------
def simulate_daily_log_returns(mean_daily, cov_daily, rng, fat_tails=False, df=4):
    """Create an array of shape (simulations, days, 2 assets) of
    correlated daily log returns."""
    # Cholesky: a matrix L with L @ L.T = covariance. Multiplying
    # independent shocks by L gives shocks with the right volatilities
    # AND the right correlation between the two assets.
    L = np.linalg.cholesky(cov_daily)

    shape = (N_SIMULATIONS, HORIZON_DAYS, 2)
    if fat_tails:
        # Student t shocks, rescaled so their variance is still 1
        z = rng.standard_t(df, size=shape) / np.sqrt(df / (df - 2))
    else:
        z = rng.standard_normal(size=shape)

    return mean_daily + z @ L.T


def portfolio_results(daily_log_returns, equity_weight):
    """Buy and hold portfolio (no rebalancing during the year).
    Returns end-of-year values and day-one returns for every path."""
    growth = np.exp(daily_log_returns.sum(axis=1))          # (sims, 2)
    weights = np.array([equity_weight, 1 - equity_weight])
    end_values = INITIAL_VALUE * (growth @ weights)          # (sims,)
    day_one = (np.exp(daily_log_returns[:, 0, :]) - 1) @ weights
    return end_values, day_one


def risk_metrics(end_values, day_one):
    """Turn simulated outcomes into the numbers a risk team reports."""
    pnl = end_values - INITIAL_VALUE
    annual_return = end_values / INITIAL_VALUE - 1
    cutoff = (1 - CONFIDENCE) * 100                # 5th percentile

    var_1y = -np.percentile(pnl, cutoff)
    es_1y = -pnl[pnl <= -var_1y].mean()           # average of worst 5%
    var_1d = -np.percentile(day_one, cutoff) * INITIAL_VALUE

    return {
        "Mean return": annual_return.mean(),
        "Volatility": annual_return.std(),
        "1-day 95% VaR ($)": var_1d,
        "1-year 95% VaR ($)": var_1y,
        "1-year 95% ES ($)": es_1y,
        f"P(return >= {MIN_ACCEPTABLE_RETURN:.0%})": (annual_return >= MIN_ACCEPTABLE_RETURN).mean(),
        "Worst simulated year": annual_return.min(),
    }


# ---------------------------------------------------------------
# 4. MAIN PROGRAM
# ---------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    log_returns = load_log_returns()
    mean_daily, cov_daily = estimate_parameters(log_returns)

    ann_mean = mean_daily * HORIZON_DAYS
    ann_vol = np.sqrt(np.diag(cov_daily) * HORIZON_DAYS)
    corr = cov_daily[0, 1] / np.sqrt(cov_daily[0, 0] * cov_daily[1, 1])
    print("\nInputs (annualised)")
    print(f"  Equity: mean log return {ann_mean[0]:.2%}, volatility {ann_vol[0]:.2%}")
    print(f"  Bonds:  mean log return {ann_mean[1]:.2%}, volatility {ann_vol[1]:.2%}")
    print(f"  Correlation: {corr:.2f}")

    # --- Normal simulation for every allocation ---
    sims = simulate_daily_log_returns(mean_daily, cov_daily, rng)
    rows = {}
    all_returns = {}
    for w in EQUITY_WEIGHTS:
        end_values, day_one = portfolio_results(sims, w)
        label = f"{w:.0%} equity / {1 - w:.0%} bonds"
        rows[label] = risk_metrics(end_values, day_one)
        all_returns[label] = end_values / INITIAL_VALUE - 1
    results = pd.DataFrame(rows).T
    print(f"\nMonte Carlo results ({N_SIMULATIONS:,} paths, normal returns, $1m portfolio)")
    print(format_table(results).to_string())

    # --- Sanity check against history (historical simulation VaR) ---
    if log_returns is not None:
        simple = np.exp(log_returns) - 1
        hist = simple.iloc[:, 0] * 0.6 + simple.iloc[:, 1] * 0.4
        hist_var = -np.percentile(hist, (1 - CONFIDENCE) * 100) * INITIAL_VALUE
        mc_var = rows["60% equity / 40% bonds"]["1-day 95% VaR ($)"]
        print(f"\nCheck, 60/40 1-day 95% VaR: Monte Carlo ${mc_var:,.0f} "
              f"vs historical simulation ${hist_var:,.0f}")

    # --- Fat tails: same inputs, Student t shocks ---
    sims_t = simulate_daily_log_returns(mean_daily, cov_daily, rng, fat_tails=True)
    day_t = portfolio_results(sims_t, 0.6)[1]
    print("\nFat tails check, 60/40 portfolio, 1-day 99% VaR and Expected Shortfall")
    day_n = portfolio_results(sims, 0.6)[1]
    for name, d in (("Normal", day_n), ("Student t (df=4)", day_t)):
        cut = np.percentile(d, 1)
        print(f"  {name:<17} 1-day 99% VaR ${-cut * INITIAL_VALUE:,.0f}, "
              f"99% ES ${-d[d <= cut].mean() * INITIAL_VALUE:,.0f}")

    # --- Stress scenarios (instant shocks, not probabilities) ---
    scenarios = {
        "2008 style: equities -35%, bonds +5%": (-0.35, 0.05),
        "2022 style: equities -20%, bonds -13%": (-0.20, -0.13),
        "Rate shock: equities -10%, bonds -8%": (-0.10, -0.08),
    }
    stress = pd.DataFrame({
        name: {f"{w:.0%} equity": INITIAL_VALUE * (w * eq + (1 - w) * bd) for w in EQUITY_WEIGHTS}
        for name, (eq, bd) in scenarios.items()
    })
    print("\nStress test P&L ($)")
    print(stress.round(0).to_string())

    # --- Save results and charts ---
    results.to_csv(OUTPUT_DIR / "mc_results.csv")
    stress.to_csv(OUTPUT_DIR / "mc_stress.csv")
    make_charts(all_returns, sims)
    print(f"\nSaved mc_results.csv, mc_stress.csv, mc_distributions.png and "
          f"mc_paths.png to {OUTPUT_DIR}")


def format_table(df):
    """Make the results table readable in the Terminal."""
    out = df.copy().astype(object)
    for col in df.columns:
        if "$" in col:
            out[col] = df[col].map(lambda x: f"${x:,.0f}")
        else:
            out[col] = df[col].map(lambda x: f"{x:.1%}")
    return out


def make_charts(all_returns, sims):
    # Chart 1: distribution of one-year returns for three portfolios
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in ["100% equity / 0% bonds", "60% equity / 40% bonds", "20% equity / 80% bonds"]:
        r = all_returns[label]
        _, _, bars = ax.hist(r, bins=120, density=True, alpha=0.45, label=label)
        colour = bars[0].get_facecolor()[:3]        # same colour as the histogram
        ax.axvline(np.percentile(r, 5), color=colour, linestyle="--", linewidth=1.5)
    ax.axvline(MIN_ACCEPTABLE_RETURN, color="black", linewidth=1, label="Minimum acceptable return")
    ax.set_title("Simulated one-year returns (dashed lines = 5th percentile, the 95% VaR point)")
    ax.set_xlabel("One-year return")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mc_distributions.png", dpi=150)

    # Chart 2: 100 example paths for the 60/40 portfolio
    weights = np.array([0.6, 0.4])
    growth_paths = np.exp(np.cumsum(sims[:100], axis=1))      # (100, days, 2)
    values = INITIAL_VALUE * (growth_paths @ weights)          # (100, days)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(values.T, linewidth=0.6, alpha=0.6)
    ax.axhline(INITIAL_VALUE, color="black", linewidth=1)
    ax.set_title("100 simulated paths, 60/40 portfolio")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Portfolio value ($)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mc_paths.png", dpi=150)
    plt.close("all")


# This line means "run main() when the file is run directly"
if __name__ == "__main__":
    main()
