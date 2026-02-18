"""
Backtester — Regime-based strategy with 8-confirmation voting + leverage.

Entry logic:
  - Current regime must be bullish (Mild Bullish / Bull Run / Strong Bull Run)
  - At least N out of 8 confirmation signals must pass

Exit logic:
  - Regime changes to bearish (Crash / Bear Market)

Risk management:
  - Configurable leverage (default 2.5x)
  - Cooldown period after exit (default 48 hours)
  - Position sizing: 100% of equity per trade (with leverage)

Confirmations (8 votes):
  1. RSI(14) < 90          — not overbought extreme
  2. Momentum(10) > 1%     — positive short-term momentum
  3. Volatility(20) < 6%   — not excessively volatile
  4. Volume > SMA(20)      — above-average volume
  5. ADX(14) > 25          — trending market
  6. Price > EMA(50)       — above medium-term trend
  7. Price > EMA(200)      — above long-term trend
  8. MACD > Signal         — bullish MACD cross
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hmm_engine import BULLISH_REGIMES, BEARISH_REGIMES


# ─────────────────────────────────────────────────────────────────────────────
# Confirmation definitions
# ─────────────────────────────────────────────────────────────────────────────

CONFIRMATION_NAMES = [
    "RSI < 90",
    "Momentum > 1%",
    "Volatility < 6%",
    "Volume > SMA20",
    "ADX > 25",
    "Price > EMA50",
    "Price > EMA200",
    "MACD > Signal",
]


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    entry_bar: int
    entry_price: float
    entry_time: object
    exit_bar: int | None = None
    exit_price: float | None = None
    exit_time: object | None = None
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    entry_regime: int = 0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    equity_curve: np.ndarray         # equity value per bar
    bh_curve: np.ndarray             # buy & hold equity per bar
    trades: list[Trade]              # completed round-trip trades
    signals: np.ndarray              # signal per bar: 0=cash, 1=long, 2=holding
    confirmations_df: pd.DataFrame   # 8 confirmation columns per bar
    current_signal: str              # "LONG ENTRY" / "LONG HOLDING" / "CASH" / "EXIT"
    current_confirmations: dict      # {name: bool} for latest bar
    current_votes: int               # number of passed confirmations at latest bar
    total_return_pct: float
    alpha_pct: float
    sharpe_ratio: float
    bh_sharpe: float
    win_rate_pct: float
    max_drawdown_pct: float
    bh_max_drawdown_pct: float
    n_trades: int
    initial_capital: float
    final_equity: float


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────

class Backtester:
    """
    Run a regime-based backtest with confirmation voting.

    Parameters
    ----------
    leverage           : Position leverage multiplier.
    required_confirms  : Minimum confirmations to enter (out of 8).
    cooldown_bars      : Bars to wait after exit before re-entry.
    initial_capital    : Starting portfolio value in USD.
    """

    def __init__(
        self,
        leverage: float = 2.5,
        required_confirms: int = 7,
        cooldown_bars: int = 48,
        initial_capital: float = 100_000.0,
    ):
        self.leverage = leverage
        self.required_confirms = required_confirms
        self.cooldown_bars = cooldown_bars
        self.initial_capital = initial_capital

    # ──────────────────────────────────────────────────────────────────────────
    # Technical indicators
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Add all technical indicator columns needed for confirmations.

        All indicators computed natively with pandas/numpy (no external ta library).
        """
        df = df.copy()

        close = df["close"]
        high = df["high"]
        low = df["low"]

        # RSI(14) — Wilder smoothing via ewm(com=13)
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=13, adjust=False).mean()
        avg_loss = loss.ewm(com=13, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

        # Momentum: 10-bar percentage return
        df["momentum"] = close.pct_change(10) * 100

        # Volatility: 20-bar rolling std of returns, annualized for hourly
        hourly_returns = close.pct_change()
        df["volatility"] = hourly_returns.rolling(20).std() * np.sqrt(24 * 365) * 100

        # Volume SMA(20)
        df["vol_sma20"] = df["volume"].rolling(20).mean()

        # ADX(14) — Average Directional Index
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr14 = tr.ewm(com=13, adjust=False).mean()

        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=df.index,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=df.index,
        )
        plus_di = 100 * plus_dm.ewm(com=13, adjust=False).mean() / atr14.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(com=13, adjust=False).mean() / atr14.replace(0, np.nan)
        dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
        df["adx"] = dx.ewm(com=13, adjust=False).mean()

        # EMA(50) and EMA(200)
        df["ema50"] = close.ewm(span=50, adjust=False).mean()
        df["ema200"] = close.ewm(span=200, adjust=False).mean()

        # MACD (12, 26, 9)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Confirmation check
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def check_confirmations(row: pd.Series) -> dict[str, bool]:
        """Evaluate all 8 confirmations for a single bar."""
        rsi = row.get("rsi", 50.0)
        mom = row.get("momentum", 0.0)
        vol = row.get("volatility", 10.0)
        volume = row.get("volume", 0.0)
        vol_sma = row.get("vol_sma20", 0.0)
        adx = row.get("adx", 0.0)
        price = row.get("close", 0.0)
        ema50 = row.get("ema50", 0.0)
        ema200 = row.get("ema200", 0.0)
        macd = row.get("macd", 0.0)
        macd_sig = row.get("macd_signal", 0.0)

        # Handle NaN
        def safe(v, default=0.0):
            return default if (v is None or (isinstance(v, float) and np.isnan(v))) else v

        rsi = safe(rsi, 50.0)
        mom = safe(mom, 0.0)
        vol = safe(vol, 10.0)
        volume = safe(volume, 0.0)
        vol_sma = safe(vol_sma, 0.0)
        adx = safe(adx, 0.0)
        ema50 = safe(ema50, 0.0)
        ema200 = safe(ema200, 0.0)
        macd = safe(macd, 0.0)
        macd_sig = safe(macd_sig, 0.0)

        return {
            "RSI < 90":         rsi < 90,
            "Momentum > 1%":    mom > 1.0,
            "Volatility < 6%":  vol < 6.0,
            "Volume > SMA20":   volume > vol_sma and vol_sma > 0,
            "ADX > 25":         adx > 25,
            "Price > EMA50":    price > ema50 and ema50 > 0,
            "Price > EMA200":   price > ema200 and ema200 > 0,
            "MACD > Signal":    macd > macd_sig,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Main backtest loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame, regimes: np.ndarray) -> BacktestResult:
        """
        Execute the backtest.

        Parameters
        ----------
        df       : OHLCV DataFrame (will have indicators added).
        regimes  : Array of regime labels (0..6) per bar.
                   Length = len(df) - 1 because HMM drops first bar.

        Returns
        -------
        BacktestResult with equity curves, trades, and metrics.
        """
        df = self.compute_indicators(df)

        # Align regimes with df (HMM drops first bar)
        offset = len(df) - len(regimes)
        full_regimes = np.zeros(len(df), dtype=int)
        full_regimes[offset:] = regimes

        warmup = max(200, offset)  # EMA200 needs warmup
        n = len(df)

        # State tracking
        equity = self.initial_capital
        equity_curve = np.full(n, self.initial_capital)
        bh_curve = np.full(n, self.initial_capital)
        signals = np.zeros(n, dtype=int)  # 0=cash, 1=entry, 2=holding
        confirm_records = []

        trades: list[Trade] = []
        in_position = False
        entry_price = 0.0
        entry_bar = 0
        entry_time = None
        entry_regime = 0
        cooldown_until = 0

        # Buy & hold reference
        bh_entry_price = df.iloc[warmup]["close"]

        for i in range(warmup, n):
            row = df.iloc[i]
            price = row["close"]
            regime = int(full_regimes[i])

            # Buy & hold equity
            bh_curve[i] = self.initial_capital * (price / bh_entry_price)

            # Compute confirmations
            confirms = self.check_confirmations(row)
            votes = sum(confirms.values())
            confirm_records.append({**confirms, "votes": votes, "bar": i})

            if in_position:
                # Update equity with leveraged return
                bar_return = (price / df.iloc[i - 1]["close"]) - 1.0
                leveraged_return = bar_return * self.leverage
                equity *= (1.0 + leveraged_return)
                equity_curve[i] = equity
                signals[i] = 2  # holding

                # EXIT: regime changes to bearish
                if regime in BEARISH_REGIMES:
                    pnl_pct = ((price / entry_price) - 1.0) * self.leverage * 100
                    pnl_usd = equity - self.initial_capital  # simplified
                    trade = Trade(
                        entry_bar=entry_bar,
                        entry_price=entry_price,
                        entry_time=entry_time,
                        exit_bar=i,
                        exit_price=price,
                        exit_time=df.index[i],
                        pnl_pct=pnl_pct,
                        pnl_usd=(price - entry_price) * self.leverage,
                        entry_regime=entry_regime,
                        exit_reason="Regime → Bearish",
                    )
                    trades.append(trade)
                    in_position = False
                    cooldown_until = i + self.cooldown_bars
                    signals[i] = 0

            else:
                equity_curve[i] = equity

                # ENTRY: bullish regime + enough confirmations + cooldown expired
                if (regime in BULLISH_REGIMES
                        and votes >= self.required_confirms
                        and i >= cooldown_until):
                    in_position = True
                    entry_price = price
                    entry_bar = i
                    entry_time = df.index[i]
                    entry_regime = regime
                    signals[i] = 1  # entry

        # Close any open position at end
        if in_position:
            last_price = df.iloc[-1]["close"]
            pnl_pct = ((last_price / entry_price) - 1.0) * self.leverage * 100
            trade = Trade(
                entry_bar=entry_bar,
                entry_price=entry_price,
                entry_time=entry_time,
                exit_bar=n - 1,
                exit_price=last_price,
                exit_time=df.index[-1],
                pnl_pct=pnl_pct,
                pnl_usd=(last_price - entry_price) * self.leverage,
                entry_regime=entry_regime,
                exit_reason="End of data",
            )
            trades.append(trade)

        # Backfill equity curve for warmup period
        equity_curve[:warmup] = self.initial_capital
        bh_curve[:warmup] = self.initial_capital

        # ── Performance metrics ─────────────────────────────────────────────

        final_equity = equity_curve[-1]
        total_return = ((final_equity / self.initial_capital) - 1.0) * 100
        bh_return = ((bh_curve[-1] / self.initial_capital) - 1.0) * 100
        alpha = total_return - bh_return

        # Sharpe ratio (hourly returns annualized)
        strat_returns = np.diff(equity_curve[warmup:]) / equity_curve[warmup:-1]
        strat_returns = strat_returns[np.isfinite(strat_returns)]
        sharpe = (np.mean(strat_returns) / max(np.std(strat_returns), 1e-10)) * np.sqrt(24 * 365) \
            if len(strat_returns) > 1 else 0.0

        bh_returns = np.diff(bh_curve[warmup:]) / bh_curve[warmup:-1]
        bh_returns = bh_returns[np.isfinite(bh_returns)]
        bh_sharpe = (np.mean(bh_returns) / max(np.std(bh_returns), 1e-10)) * np.sqrt(24 * 365) \
            if len(bh_returns) > 1 else 0.0

        # Win rate
        winning = sum(1 for t in trades if t.pnl_pct > 0)
        win_rate = (winning / len(trades) * 100) if trades else 0.0

        # Max drawdown
        def max_dd(curve: np.ndarray) -> float:
            peak = np.maximum.accumulate(curve)
            dd = (curve - peak) / np.maximum(peak, 1e-10) * 100
            return float(np.min(dd))

        max_drawdown = max_dd(equity_curve[warmup:])
        bh_max_dd = max_dd(bh_curve[warmup:])

        # Current state
        last_confirms = confirm_records[-1] if confirm_records else {}
        current_votes = last_confirms.get("votes", 0)
        current_confirms = {k: v for k, v in last_confirms.items() if k != "votes" and k != "bar"}
        last_regime = int(full_regimes[-1])

        if in_position:
            current_signal = "LONG HOLDING"
        elif last_regime in BULLISH_REGIMES and current_votes >= self.required_confirms:
            current_signal = "LONG ENTRY"
        elif cooldown_until > n - 1:
            current_signal = "COOLDOWN"
        else:
            current_signal = "CASH"

        confirmations_df = pd.DataFrame(confirm_records) if confirm_records else pd.DataFrame()

        return BacktestResult(
            equity_curve=equity_curve,
            bh_curve=bh_curve,
            trades=trades,
            signals=signals,
            confirmations_df=confirmations_df,
            current_signal=current_signal,
            current_confirmations=current_confirms,
            current_votes=current_votes,
            total_return_pct=round(total_return, 1),
            alpha_pct=round(alpha, 1),
            sharpe_ratio=round(sharpe, 2),
            bh_sharpe=round(bh_sharpe, 2),
            win_rate_pct=round(win_rate, 1),
            max_drawdown_pct=round(max_drawdown, 1),
            bh_max_drawdown_pct=round(bh_max_dd, 1),
            n_trades=len(trades),
            initial_capital=self.initial_capital,
            final_equity=round(final_equity, 2),
        )
