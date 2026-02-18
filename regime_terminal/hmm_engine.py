"""
HMM Engine — Hidden Markov Model for market regime detection.

Uses a 7-state Gaussian HMM trained on:
  - Log returns
  - Normalized range (high-low)/close
  - Volume change

Automatically labels regimes by sorting states by mean return:
  0 = Crash, 1 = Bear Market, 2 = Mild Bearish,
  3 = Neutral/Choppy, 4 = Mild Bullish,
  5 = Bull Run (Trend), 6 = Strong Bull Run
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
# Regime labels ordered from worst to best
# ─────────────────────────────────────────────────────────────────────────────

REGIME_LABELS = [
    "Crash",
    "Bear Market",
    "Mild Bearish",
    "Neutral / Choppy",
    "Mild Bullish",
    "Bull Run (Trend)",
    "Strong Bull Run",
]

REGIME_COLORS = [
    "#ff0040",   # Crash — bright red
    "#ff4466",   # Bear Market — softer red
    "#ff8800",   # Mild Bearish — orange
    "#888888",   # Neutral — gray
    "#44bbff",   # Mild Bullish — light blue
    "#00cc66",   # Bull Run — green
    "#00ff88",   # Strong Bull Run — bright green
]

# Regimes considered "bullish" for entry decisions
BULLISH_REGIMES = {4, 5, 6}   # Mild Bullish, Bull Run, Strong Bull Run
BEARISH_REGIMES = {0, 1}      # Crash, Bear Market


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeResult:
    """Holds all outputs from HMM training + regime detection."""
    states: np.ndarray                # regime label index per bar (0..6)
    posteriors: np.ndarray            # posterior probabilities per bar (N x n_states)
    state_means: np.ndarray           # mean return per labeled regime (7,)
    state_vols: np.ndarray            # volatility per labeled regime (7,)
    current_regime: int               # current regime label index
    current_confidence: float         # posterior probability of current regime
    n_samples: int                    # total training samples
    n_states: int                     # number of HMM states
    label_map: dict[int, str]         # {0: "Crash", ..., 6: "Strong Bull Run"}
    color_map: dict[int, str]         # {0: "#ff0040", ...}
    transition_matrix: np.ndarray     # state transition probabilities (7x7)


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class HMMEngine:
    """
    Trains a Gaussian HMM on market features and detects regimes.

    Parameters
    ----------
    n_states : Number of hidden states (default 7).
    n_iter   : Max EM iterations for training.
    """

    def __init__(self, n_states: int = 7, n_iter: int = 200):
        self.n_states = n_states
        self.n_iter = n_iter
        self._model: GaussianHMM | None = None
        self._scaler = StandardScaler()
        self._sort_idx: np.ndarray | None = None  # mapping raw state → sorted label

    # ──────────────────────────────────────────────────────────────────────────
    # Feature engineering
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_features(df: pd.DataFrame) -> np.ndarray:
        """
        Extract 3 features per bar:
          1. Log return: ln(close_t / close_{t-1})
          2. Normalized range: (high - low) / close
          3. Volume change: ln(volume_t / volume_{t-1})
        """
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        volume = df["volume"].values.astype(float)

        # Avoid division by zero
        close_prev = np.roll(close, 1)
        close_prev[0] = close[0]
        vol_prev = np.roll(volume, 1)
        vol_prev[0] = max(volume[0], 1.0)

        log_returns = np.log(np.maximum(close / close_prev, 1e-10))
        norm_range = (high - low) / np.maximum(close, 1e-10)
        vol_change = np.log(np.maximum(volume / np.maximum(vol_prev, 1.0), 1e-10))

        features = np.column_stack([log_returns, norm_range, vol_change])

        # Replace inf/nan
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # Drop first row (lookback artifact)
        return features[1:]

    # ──────────────────────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> RegimeResult:
        """
        Train HMM on OHLCV data and return regime detection results.

        The raw HMM states are re-sorted by mean return so that
        state 0 = worst (Crash) and state N-1 = best (Strong Bull Run).
        """
        features_raw = self._build_features(df)
        n_samples = len(features_raw)

        # Scale features
        features = self._scaler.fit_transform(features_raw)

        # Train HMM
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="full",
                n_iter=self.n_iter,
                random_state=42,
                tol=1e-4,
            )
            self._model.fit(features)

        # Decode states (Viterbi)
        raw_states = self._model.predict(features)
        posteriors = self._model.predict_proba(features)

        # Compute mean return per raw state (feature 0 = log return before scaling)
        raw_returns = features_raw[:, 0]
        raw_mean_returns = np.array([
            raw_returns[raw_states == s].mean() if (raw_states == s).any() else 0.0
            for s in range(self.n_states)
        ])

        # Sort states by mean return (ascending: worst → best)
        self._sort_idx = np.argsort(raw_mean_returns)
        inv_sort = np.zeros(self.n_states, dtype=int)
        for new_label, old_state in enumerate(self._sort_idx):
            inv_sort[old_state] = new_label

        # Re-label states
        sorted_states = inv_sort[raw_states]

        # Re-order posteriors to match sorted labels
        sorted_posteriors = posteriors[:, self._sort_idx]

        # Re-order transition matrix
        raw_transmat = self._model.transmat_
        sorted_transmat = raw_transmat[np.ix_(self._sort_idx, self._sort_idx)]

        # Compute stats per sorted regime
        state_means = np.array([
            raw_returns[sorted_states == s].mean() if (sorted_states == s).any() else 0.0
            for s in range(self.n_states)
        ])
        state_vols = np.array([
            raw_returns[sorted_states == s].std() if (sorted_states == s).any() else 0.0
            for s in range(self.n_states)
        ])

        # Current regime (last bar)
        current_regime = int(sorted_states[-1])
        current_confidence = float(sorted_posteriors[-1, current_regime])

        # Build label/color maps (handle case where n_states != 7)
        labels = REGIME_LABELS[:self.n_states] if self.n_states <= 7 else \
            [f"State {i}" for i in range(self.n_states)]
        colors = REGIME_COLORS[:self.n_states] if self.n_states <= 7 else \
            [f"hsl({int(i * 360 / self.n_states)}, 70%, 50%)" for i in range(self.n_states)]

        label_map = {i: labels[i] for i in range(self.n_states)}
        color_map = {i: colors[i] for i in range(self.n_states)}

        return RegimeResult(
            states=sorted_states,
            posteriors=sorted_posteriors,
            state_means=state_means,
            state_vols=state_vols,
            current_regime=current_regime,
            current_confidence=current_confidence,
            n_samples=n_samples,
            n_states=self.n_states,
            label_map=label_map,
            color_map=color_map,
            transition_matrix=sorted_transmat,
        )
