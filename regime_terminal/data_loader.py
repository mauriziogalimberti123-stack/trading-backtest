"""
Data Loader — Yahoo Finance market data fetching.

Handles hourly OHLCV data with proper error handling for
multi-index columns and timezone normalization.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


# Tickers available in the dashboard
TICKERS = {
    "BTC-USD":  "Bitcoin",
    "ETH-USD":  "Ethereum",
    "SOL-USD":  "Solana",
    "SPY":      "S&P 500 ETF",
    "QQQ":      "Nasdaq 100 ETF",
    "GLD":      "Gold ETF",
    "AAPL":     "Apple",
    "NVDA":     "NVIDIA",
    "TSLA":     "Tesla",
    "MSFT":     "Microsoft",
    "AMZN":     "Amazon",
    "GOOGL":    "Alphabet",
}

PERIODS = {
    "6mo":  "6 Months",
    "1y":   "1 Year",
    "2y":   "2 Years",
}


def fetch_ohlcv(
    ticker: str,
    period: str = "2y",
    interval: str = "1h",
) -> pd.DataFrame:
    """
    Fetch OHLCV data from Yahoo Finance.

    Returns a DataFrame with lowercase columns: open, high, low, close, volume.
    Index is a timezone-naive datetime.

    Raises ValueError if no data is returned.
    """
    raw = yf.download(ticker, period=period, interval=interval, progress=False)

    if raw is None or raw.empty:
        raise ValueError(f"No data returned for {ticker} (period={period}, interval={interval})")

    # Handle multi-level columns (yfinance sometimes returns MultiIndex)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=str.lower)

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[["open", "high", "low", "close", "volume"]].copy()

    # Remove timezone info for consistency
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Drop rows with any NaN in OHLC
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)

    if len(df) < 200:
        raise ValueError(f"Insufficient data: only {len(df)} bars (need ≥200)")

    return df
