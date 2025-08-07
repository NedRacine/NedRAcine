#!/usr/bin/env python3
import os
import sys
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import skew, kurtosis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm


OUTPUT_DIR = "/workspace/output"
DATA_DIR = "/workspace/data"


@dataclass
class TickerStats:
    ticker: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    num_days: int
    num_trading_days: int
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    var_95_daily: float
    es_95_daily: float
    skewness_daily: float
    excess_kurtosis_daily: float


def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def download_adjusted_close(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    data = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    # yfinance returns MultiIndex columns when multiple tickers
    if isinstance(data.columns, pd.MultiIndex):
        adj_close = data["Adj Close"].copy()
    else:
        adj_close = data[["Adj Close"]].copy()
        adj_close.columns = tickers
    adj_close = adj_close.dropna(how="all")
    return adj_close


def compute_log_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    return np.log(price_df / price_df.shift(1)).dropna(how="all")


def compute_drawdowns(price_series: pd.Series) -> pd.Series:
    running_max = price_series.cummax()
    drawdown = price_series / running_max - 1.0
    return drawdown


def compute_var_es(returns: pd.Series, alpha: float = 0.95) -> Tuple[float, float]:
    if returns.empty:
        return (float("nan"), float("nan"))
    # Historical VaR/ES (left tail). For 95% VaR, we look at 5% quantile
    q = 1.0 - alpha
    var_level = returns.quantile(q)
    tail = returns[returns <= var_level]
    es = tail.mean() if not tail.empty else float("nan")
    return var_level, es


def annualize_return_from_log(log_returns: pd.Series, trading_days: int = 252) -> float:
    if log_returns.empty:
        return float("nan")
    mu = log_returns.mean()
    return math.exp(mu * trading_days) - 1.0


def annualize_volatility(log_returns: pd.Series, trading_days: int = 252) -> float:
    if log_returns.empty:
        return float("nan")
    return log_returns.std(ddof=1) * math.sqrt(trading_days)


def summarize_ticker(
    ticker: str,
    prices: pd.Series,
    log_returns: pd.Series,
) -> TickerStats:
    start_date = prices.dropna().index.min()
    end_date = prices.dropna().index.max()
    num_days = (end_date - start_date).days
    num_trading_days = prices.dropna().shape[0]

    ann_ret = annualize_return_from_log(log_returns)
    ann_vol = annualize_volatility(log_returns)
    sharpe = ann_ret / ann_vol if ann_vol and not np.isnan(ann_vol) and ann_vol != 0 else float("nan")

    drawdowns = compute_drawdowns(prices.dropna())
    max_dd = drawdowns.min() if not drawdowns.empty else float("nan")

    var95, es95 = compute_var_es(log_returns, alpha=0.95)

    sk = skew(log_returns, bias=False, nan_policy="omit") if not log_returns.empty else float("nan")
    kt = kurtosis(log_returns, fisher=True, bias=False, nan_policy="omit") if not log_returns.empty else float("nan")

    return TickerStats(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        num_days=num_days,
        num_trading_days=num_trading_days,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        var_95_daily=var95,
        es_95_daily=es95,
        skewness_daily=sk,
        excess_kurtosis_daily=kt,
    )


def compute_pairwise_beta(x: pd.Series, y: pd.Series) -> Dict[str, float]:
    # y ~ alpha + beta * x
    df = pd.concat({"x": x, "y": y}, axis=1).dropna()
    if df.shape[0] < 10:
        return {"beta": float("nan"), "alpha": float("nan"), "r2": float("nan")}
    X = sm.add_constant(df["x"])  # alpha term
    model = sm.OLS(df["y"], X).fit()
    beta = model.params.get("x", float("nan"))
    alpha = model.params.get("const", float("nan"))
    r2 = model.rsquared
    return {"beta": float(beta), "alpha": float(alpha), "r2": float(r2)}


def save_csv(df: pd.DataFrame, filename: str) -> None:
    path = os.path.join(DATA_DIR, filename)
    df.to_csv(path, index=True)
    print(f"Saved: {path}")


def plot_prices(prices: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    prices.plot(ax=plt.gca())
    plt.title("Adjusted Close Prices (5Y)")
    plt.ylabel("Price (USD)")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "prices.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_cumulative_returns(log_returns: pd.DataFrame) -> None:
    cum = (log_returns.fillna(0).cumsum()).apply(np.exp) - 1.0
    plt.figure(figsize=(10, 5))
    cum.plot(ax=plt.gca())
    plt.title("Cumulative Return from Log Returns (5Y)")
    plt.ylabel("Cumulative Return")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "cumulative_returns.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_rolling_volatility(log_returns: pd.DataFrame, window: int = 252) -> None:
    rolling_vol = log_returns.rolling(window).std() * math.sqrt(252)
    plt.figure(figsize=(10, 5))
    rolling_vol.plot(ax=plt.gca())
    plt.title(f"Rolling {window}-Day Annualized Volatility")
    plt.ylabel("Annualized Volatility")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "rolling_volatility.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_drawdowns(prices: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    for col in prices.columns:
        dd = compute_drawdowns(prices[col].dropna())
        dd.plot(ax=plt.gca(), label=col)
    plt.title("Drawdowns from Peak (5Y)")
    plt.ylabel("Drawdown")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "drawdowns.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_scatter_with_regression(x: pd.Series, y: pd.Series, xlabel: str, ylabel: str, title: str, filename: str) -> None:
    df = pd.concat({"x": x, "y": y}, axis=1).dropna()
    if df.empty:
        return
    plt.figure(figsize=(6, 6))
    sns.regplot(x="x", y="y", data=df, scatter_kws={"alpha": 0.5, "s": 12})
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def format_pct(x: float) -> str:
    if pd.isna(x):
        return "nan"
    return f"{x*100:.2f}%"


def format_float(x: float, decimals: int = 2) -> str:
    if pd.isna(x):
        return "nan"
    fmt = f"{{:.{decimals}f}}"
    return fmt.format(float(x))


def main() -> None:
    ensure_dirs()

    tickers = ["AAPL", "JPM"]
    prices = download_adjusted_close(tickers, period="5y")
    prices = prices[tickers]  # enforce column order
    save_csv(prices, "adjusted_close_5y.csv")

    log_returns = compute_log_returns(prices)
    save_csv(log_returns, "log_returns_daily.csv")

    # Compute per-ticker stats
    stats_list: list[TickerStats] = []
    for t in tickers:
        stats_list.append(summarize_ticker(t, prices[t], log_returns[t]))

    stats_df = pd.DataFrame([
        {
            "ticker": s.ticker,
            "start_date": s.start_date.date() if pd.notna(s.start_date) else None,
            "end_date": s.end_date.date() if pd.notna(s.end_date) else None,
            "num_days": s.num_days,
            "num_trading_days": s.num_trading_days,
            "annualized_return": s.annualized_return,
            "annualized_volatility": s.annualized_volatility,
            "sharpe_ratio": s.sharpe_ratio,
            "max_drawdown": s.max_drawdown,
            "var_95_daily": s.var_95_daily,
            "es_95_daily": s.es_95_daily,
            "skewness_daily": s.skewness_daily,
            "excess_kurtosis_daily": s.excess_kurtosis_daily,
        }
        for s in stats_list
    ]).set_index("ticker")

    save_csv(stats_df, "ticker_stats.csv")

    # Correlation
    corr = log_returns.corr()
    save_csv(corr, "correlation_log_returns.csv")

    # Pairwise betas using daily log returns
    beta_aapl_on_jpm = compute_pairwise_beta(log_returns["JPM"], log_returns["AAPL"])  # AAPL ~ JPM
    beta_jpm_on_aapl = compute_pairwise_beta(log_returns["AAPL"], log_returns["JPM"])  # JPM ~ AAPL

    beta_df = pd.DataFrame(
        {
            "AAPL_on_JPM": beta_aapl_on_jpm,
            "JPM_on_AAPL": beta_jpm_on_aapl,
        }
    )
    save_csv(beta_df, "pairwise_betas.csv")

    # Plots
    plot_prices(prices)
    plot_cumulative_returns(log_returns)
    plot_rolling_volatility(log_returns)
    plot_drawdowns(prices)
    plot_scatter_with_regression(
        x=log_returns["JPM"],
        y=log_returns["AAPL"],
        xlabel="JPM Daily Log Return",
        ylabel="AAPL Daily Log Return",
        title="AAPL vs JPM Daily Log Returns",
        filename="scatter_aapl_vs_jpm.png",
    )

    # Console summary
    print("\n=== Summary (Daily log returns, 5Y) ===")
    for s in stats_list:
        print(
            f"{s.ticker}: Ann Return {format_pct(s.annualized_return)}, "
            f"Ann Vol {format_pct(s.annualized_volatility)}, Sharpe {format_float(s.sharpe_ratio)}, "
            f"Max DD {format_pct(s.max_drawdown)}, VaR95 {format_pct(s.var_95_daily)}, ES95 {format_pct(s.es_95_daily)}"
        )

    print("\nCorrelation (daily log returns):")
    print(corr)

    print("\nPairwise betas (daily log returns):")
    print(beta_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)