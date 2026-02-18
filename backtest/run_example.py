"""
Esempio d'uso del backtest engine — dati sintetici XAU/USD 1 minuto.

Sostituisci il blocco "# Carica dati reali" con il tuo CSV o la tua fonte dati
(MetaTrader export, Yahoo Finance, ecc.).
"""

import numpy as np
import pandas as pd

from hedge_backtest import Direction, HedgeBacktest


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dati: usa dati reali o genera una serie sintetica per test rapido
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_gold(n_bars: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Genera dati OHLC sintetici con movimento browniano geometrico
    calibrato su XAU/USD 1-minuto (volatilità ~$0.50/bar).
    """
    rng = np.random.default_rng(seed)
    dt      = 1 / (60 * 24 * 252)       # 1 minuto in anni
    mu      = 0.0                         # nessun drift
    sigma   = 0.12                        # volatilità annualizzata ~12%
    S0      = 2000.0                      # prezzo iniziale

    returns = rng.normal(mu * dt, sigma * np.sqrt(dt), n_bars)
    closes  = S0 * np.exp(np.cumsum(returns))

    # OHLC approssimativo: spread intra-candela ~$0.30
    spread = np.abs(rng.normal(0, 0.30, n_bars))
    opens  = closes - rng.uniform(-spread / 2, spread / 2, n_bars)
    highs  = np.maximum(opens, closes) + np.abs(rng.normal(0, 0.15, n_bars))
    lows   = np.minimum(opens, closes) - np.abs(rng.normal(0, 0.15, n_bars))

    idx = pd.date_range("2024-01-02 09:00", periods=n_bars, freq="1min")
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)


# ─── Carica dati reali (decommentare e adattare) ───────────────────────────
#
# df = pd.read_csv("XAUUSD_M1.csv", index_col=0, parse_dates=True)
# df.columns = df.columns.str.lower()          # → open, high, low, close
# df = df[["open", "high", "low", "close"]]
#
# ───────────────────────────────────────────────────────────────────────────

df = generate_synthetic_gold(n_bars=3000)

print(f"Dati caricati: {len(df)} barre | {df.index[0]} → {df.index[-1]}")
print(f"Range prezzo: ${df['close'].min():.2f} — ${df['close'].max():.2f}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Configura e avvia il backtest
# ─────────────────────────────────────────────────────────────────────────────

bt = HedgeBacktest(
    tp_usd       = 3.0,   # TP e distanza hedge in USD
    ema_fast     = 3,
    ema_mid      = 8,
    ema_slow     = 13,
    rsi_period   = 7,
    rsi_bull     = 52.0,
    rsi_bear     = 48.0,
    body_min_pct = 0.50,
    lot_size     = 1.0,   # 1 oz per posizione
)

# auto_entry_every=40: apre un trade ogni 40 barre (per test distribuito)
log = bt.run(df, auto_entry_every=40)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Risultati
# ─────────────────────────────────────────────────────────────────────────────

print("═" * 55)
print("  TRADE LOG (primi 30 eventi)")
print("═" * 55)
if not log.empty:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(log.head(30).to_string(index=False))
else:
    print("Nessun evento registrato.")

print()
print("═" * 55)
print("  STATISTICHE AGGREGATE")
print("═" * 55)
stats = bt.summary(log)
for k, v in stats.items():
    label = k.replace("_", " ").title()
    print(f"  {label:<30} {v}")

print()
print("═" * 55)
print("  DISTRIBUZIONE EVENTI")
print("═" * 55)
if not log.empty:
    print(log["event"].value_counts().to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 4. Analisi per tipo di chiusura
# ─────────────────────────────────────────────────────────────────────────────

if not log.empty:
    print()
    print("═" * 55)
    print("  P&L PER TIPO DI EVENTO")
    print("═" * 55)
    pnl_by_event = (
        log[log["pnl_trade"] != 0]
        .groupby("event")["pnl_trade"]
        .agg(["count", "sum", "mean"])
        .round(2)
    )
    pnl_by_event.columns = ["N", "Totale $", "Media $"]
    print(pnl_by_event.to_string())

    # Export CSV opzionale
    log.to_csv("backtest_log.csv", index=False)
    print("\nLog esportato in backtest_log.csv")
