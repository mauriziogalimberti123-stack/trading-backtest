"""
Gold Hedge Backtest Engine — XAU/USD 1 Minuto
==============================================

Simula la strategia di hedging con TP fisso e gestione della gamba superstite.

Logica:
  1. Apri posizione principale (Long/Short) con TP = +tp_usd
  2. Stop order contrario a -tp_usd: se scatta → HEDGE ATTIVO
  3. Con hedge attivo: attendi segnale EMA cross + RSI
  4. Alla chiusura della gamba perdente → setta BE target per la superstite
  5. Breakeven target = prezzo_chiusura ± tp_usd (sempre esattamente tp_usd di distanza)

Input data:
  DataFrame con colonne: open, high, low, close (indice datetime)

Dipendenze: pandas, numpy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Strutture dati
# ─────────────────────────────────────────────────────────────────────────────

class Direction(Enum):
    LONG  = "LONG"
    SHORT = "SHORT"


class TradeState(Enum):
    MAIN_ONLY  = "MAIN_ONLY"   # solo la posizione principale aperta
    HEDGED     = "HEDGED"      # entrambe le gambe aperte
    HEDGE_ONLY = "HEDGE_ONLY"  # gamba principale chiusa, hedge con BE target
    CLOSED     = "CLOSED"      # operazione conclusa


@dataclass
class Leg:
    """Singola gamba della posizione (long o short)."""
    direction: Direction
    entry_price: float
    entry_bar: int
    size: float          # oz
    tp: float            # prezzo target

    exit_price: Optional[float] = None
    exit_bar:   Optional[int]   = None

    @property
    def is_open(self) -> bool:
        return self.exit_price is None

    def pnl(self, price: float) -> float:
        """P&L in USD al prezzo fornito (o al prezzo di uscita se chiusa)."""
        p = self.exit_price if self.exit_price is not None else price
        if self.direction == Direction.LONG:
            return (p - self.entry_price) * self.size
        return (self.entry_price - p) * self.size

    def close(self, price: float, bar: int) -> float:
        """Chiude la gamba e restituisce il P&L realizzato."""
        self.exit_price = price
        self.exit_bar   = bar
        return self.pnl(price)


@dataclass
class HedgeTrade:
    """
    Coppia di posizioni in hedge.

    Matematica breakeven:
      Con entrambe aperte: combined_pnl = (X - long_entry) + (short_entry - X)
                                        = short_entry - long_entry
                                        = -(tp_usd)   [costante, sempre -3$]

      Alla chiusura della gamba perdente al prezzo X:
        - Se chiudo il LONG  (losing): SHORT deve raggiungere X - tp_usd
        - Se chiudo lo SHORT (losing): LONG  deve raggiungere X + tp_usd
    """
    main:   Leg
    hedge:  Optional[Leg] = None
    tp_usd: float = 3.0
    state:  TradeState = TradeState.MAIN_ONLY

    realized_pnl: float = 0.0

    def combined_pnl(self, price: float) -> float:
        pnl = self.main.pnl(price)
        if self.hedge and self.hedge.is_open:
            pnl += self.hedge.pnl(price)
        return pnl

    def breakeven_target(self, price_at_close: float, closing_main: bool) -> float:
        """
        Calcola il target BE per la gamba superstite.

        Args:
            price_at_close: prezzo al momento della chiusura della gamba perdente
            closing_main:   True se stiamo chiudendo il main (es. long perdente)
        """
        surviving = self.hedge if closing_main else self.main
        if surviving is None:
            raise ValueError("Nessuna gamba superstite")
        if surviving.direction == Direction.SHORT:
            return price_at_close - self.tp_usd
        return price_at_close + self.tp_usd


# ─────────────────────────────────────────────────────────────────────────────
# Engine di backtest
# ─────────────────────────────────────────────────────────────────────────────

class HedgeBacktest:
    """
    Simula la strategia hedge su dati storici OHLC.

    Parameters
    ----------
    tp_usd      : distanza TP e trigger hedge in USD
    ema_fast    : periodo EMA veloce (default 3)
    ema_mid     : periodo EMA media  (default 8)
    ema_slow    : periodo EMA lenta  (default 13)
    rsi_period  : periodo RSI        (default 7)
    rsi_bull    : soglia RSI rialzista (default 52)
    rsi_bear    : soglia RSI ribassista (default 48)
    body_min_pct: filtro corpo candela minimo (default 0.5 = 50%)
    lot_size    : dimensione lotto in oz (default 1.0)
    """

    def __init__(
        self,
        tp_usd:       float = 3.0,
        ema_fast:     int   = 3,
        ema_mid:      int   = 8,
        ema_slow:     int   = 13,
        rsi_period:   int   = 7,
        rsi_bull:     float = 52.0,
        rsi_bear:     float = 48.0,
        body_min_pct: float = 0.50,
        lot_size:     float = 1.0,
    ):
        self.tp_usd       = tp_usd
        self.ema_fast     = ema_fast
        self.ema_mid      = ema_mid
        self.ema_slow     = ema_slow
        self.rsi_period   = rsi_period
        self.rsi_bull     = rsi_bull
        self.rsi_bear     = rsi_bear
        self.body_min_pct = body_min_pct
        self.lot_size     = lot_size

        self._log: list[dict] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Indicatori tecnici
    # ──────────────────────────────────────────────────────────────────────────

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggiunge al DataFrame le colonne degli indicatori tecnici e i segnali.

        Segnali prodotti:
          sig_close_short → bull cross (chiudi SHORT, tieni LONG)
          sig_close_long  → bear cross (chiudi LONG, tieni SHORT)
        """
        df = df.copy()

        # EMA
        df["ema_f"] = df["close"].ewm(span=self.ema_fast, adjust=False).mean()
        df["ema_m"] = df["close"].ewm(span=self.ema_mid,  adjust=False).mean()
        df["ema_s"] = df["close"].ewm(span=self.ema_slow, adjust=False).mean()

        # RSI (metodo Wilder via ewm com=period-1)
        delta    = df["close"].diff()
        gain     = delta.clip(lower=0)
        loss     = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=self.rsi_period - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=self.rsi_period - 1, adjust=False).mean()
        rs       = avg_gain / avg_loss.replace(0.0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))

        # Filtro corpo candela
        rng         = (df["high"] - df["low"]).replace(0.0, np.nan)
        body        = (df["close"] - df["open"]).abs()
        df["body_pct"] = body / rng
        body_ok     = df["body_pct"] >= self.body_min_pct

        # Allineamento EMA
        bull_align = (df["ema_f"] > df["ema_m"]) & (df["ema_m"] > df["ema_s"])
        bear_align = (df["ema_f"] < df["ema_m"]) & (df["ema_m"] < df["ema_s"])

        # Cross EMA fast/mid
        bull_cross = (df["ema_f"] > df["ema_m"]) & (df["ema_f"].shift(1) <= df["ema_m"].shift(1))
        bear_cross = (df["ema_f"] < df["ema_m"]) & (df["ema_f"].shift(1) >= df["ema_m"].shift(1))

        # Segnali finali
        df["sig_close_short"] = bull_cross & bull_align & (df["rsi"] > self.rsi_bull) & body_ok
        df["sig_close_long"]  = bear_cross & bear_align & (df["rsi"] < self.rsi_bear) & body_ok

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Simulazione
    # ──────────────────────────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        entries: Optional[pd.Series] = None,
        entry_direction: Optional[pd.Series] = None,
        auto_entry_every: int = 0,
    ) -> pd.DataFrame:
        """
        Esegue il backtest sulla serie OHLC.

        Parameters
        ----------
        df              : DataFrame con colonne open/high/low/close, indice datetime
        entries         : Series bool con i bar di ingresso manuali (opzionale)
        entry_direction : Series con Direction.LONG / Direction.SHORT per ogni bar di ingresso
        auto_entry_every: ogni N barre apri automaticamente una posizione (0 = disabilitato)

        Returns
        -------
        DataFrame con il log di tutti gli eventi trade.
        """
        df = self.compute_indicators(df)
        self._log = []
        warmup = max(self.ema_slow + 10, 50)

        active: Optional[HedgeTrade] = None

        for i in range(warmup, len(df)):
            row    = df.iloc[i]
            bar_ts = df.index[i]
            price  = row["close"]
            high   = row["high"]
            low    = row["low"]

            # ── Gestione trade attivo ─────────────────────────────────────────

            if active is not None:

                # ─ Stato: solo gamba principale ──────────────────────────────
                if active.state == TradeState.MAIN_ONLY:
                    m = active.main

                    # TP colpito → chiudi tutto, profitto
                    if m.direction == Direction.LONG and high >= m.tp:
                        pnl = m.close(m.tp, i)
                        active.realized_pnl += pnl
                        active.state = TradeState.CLOSED
                        self._record(bar_ts, "TP_LONG", m.tp, pnl, active)
                        active = None
                        continue

                    if m.direction == Direction.SHORT and low <= m.tp:
                        pnl = m.close(m.tp, i)
                        active.realized_pnl += pnl
                        active.state = TradeState.CLOSED
                        self._record(bar_ts, "TP_SHORT", m.tp, pnl, active)
                        active = None
                        continue

                    # Hedge trigger
                    if m.direction == Direction.LONG and low <= m.entry_price - self.tp_usd:
                        h_entry = m.entry_price - self.tp_usd
                        active.hedge = Leg(
                            direction=Direction.SHORT,
                            entry_price=h_entry,
                            entry_bar=i,
                            size=self.lot_size,
                            tp=h_entry - self.tp_usd,  # TP iniziale dell'hedge (poi verrà sostituito)
                        )
                        active.state = TradeState.HEDGED
                        self._record(bar_ts, "HEDGE_OPEN_SHORT", h_entry, 0.0, active)

                    elif m.direction == Direction.SHORT and high >= m.entry_price + self.tp_usd:
                        h_entry = m.entry_price + self.tp_usd
                        active.hedge = Leg(
                            direction=Direction.LONG,
                            entry_price=h_entry,
                            entry_bar=i,
                            size=self.lot_size,
                            tp=h_entry + self.tp_usd,
                        )
                        active.state = TradeState.HEDGED
                        self._record(bar_ts, "HEDGE_OPEN_LONG", h_entry, 0.0, active)

                # ─ Stato: hedge attivo (entrambe aperte) ─────────────────────
                elif active.state == TradeState.HEDGED:
                    m = active.main
                    h = active.hedge

                    # Segnale: chiudi il LONG (main o hedge), tieni SHORT
                    # → scatta quando segnale ribassista e c'è un LONG aperto
                    if row["sig_close_long"]:
                        # Determina quale gamba long è la perdente
                        losing_leg    = m if m.direction == Direction.LONG else h
                        surviving_leg = h if m.direction == Direction.LONG else m
                        closing_main  = (losing_leg is m)

                        be_target = active.breakeven_target(price, closing_main)
                        surviving_leg.tp = be_target

                        pnl_lost = losing_leg.close(price, i)
                        active.realized_pnl += pnl_lost
                        active.state = TradeState.HEDGE_ONLY
                        # Aggiusta riferimenti
                        if closing_main:
                            active.main  = surviving_leg
                            active.hedge = None
                        else:
                            active.hedge = None  # l'hedge era il long perdente

                        self._record(bar_ts, "CLOSE_LONG_KEEP_SHORT", price,
                                     pnl_lost, active, be_target=be_target)

                    # Segnale: chiudi lo SHORT (main o hedge), tieni LONG
                    elif row["sig_close_short"]:
                        losing_leg    = m if m.direction == Direction.SHORT else h
                        surviving_leg = h if m.direction == Direction.SHORT else m
                        closing_main  = (losing_leg is m)

                        be_target = active.breakeven_target(price, closing_main)
                        surviving_leg.tp = be_target

                        pnl_lost = losing_leg.close(price, i)
                        active.realized_pnl += pnl_lost
                        active.state = TradeState.HEDGE_ONLY
                        if closing_main:
                            active.main  = surviving_leg
                            active.hedge = None
                        else:
                            active.hedge = None

                        self._record(bar_ts, "CLOSE_SHORT_KEEP_LONG", price,
                                     pnl_lost, active, be_target=be_target)

                # ─ Stato: solo gamba superstite con BE target ─────────────────
                elif active.state == TradeState.HEDGE_ONLY:
                    m = active.main  # la gamba superstite è sempre in main dopo la pulizia

                    if m.direction == Direction.SHORT and low <= m.tp:
                        pnl = m.close(m.tp, i)
                        active.realized_pnl += pnl
                        active.state = TradeState.CLOSED
                        self._record(bar_ts, "BE_SHORT_HIT", m.tp, pnl, active)
                        active = None
                        continue

                    if m.direction == Direction.LONG and high >= m.tp:
                        pnl = m.close(m.tp, i)
                        active.realized_pnl += pnl
                        active.state = TradeState.CLOSED
                        self._record(bar_ts, "BE_LONG_HIT", m.tp, pnl, active)
                        active = None
                        continue

            # ── Apertura nuovo trade ─────────────────────────────────────────

            if active is None:
                new_dir = None

                if entries is not None and entry_direction is not None:
                    if entries.iloc[i]:
                        new_dir = entry_direction.iloc[i]
                elif auto_entry_every > 0 and i % auto_entry_every == 0:
                    # Alterna Long/Short per test distribuito
                    new_dir = Direction.LONG if (i // auto_entry_every) % 2 == 0 else Direction.SHORT

                if new_dir is not None:
                    tp_p = price + self.tp_usd if new_dir == Direction.LONG else price - self.tp_usd
                    main_leg = Leg(
                        direction=new_dir,
                        entry_price=price,
                        entry_bar=i,
                        size=self.lot_size,
                        tp=tp_p,
                    )
                    active = HedgeTrade(main=main_leg, tp_usd=self.tp_usd)
                    self._record(bar_ts, f"OPEN_{new_dir.value}", price, 0.0, active)

        return pd.DataFrame(self._log)

    # ──────────────────────────────────────────────────────────────────────────
    # Statistiche
    # ──────────────────────────────────────────────────────────────────────────

    def summary(self, log: Optional[pd.DataFrame] = None) -> dict:
        """Restituisce le statistiche aggregate del backtest."""
        df = log if log is not None else pd.DataFrame(self._log)
        if df.empty:
            return {"error": "Nessun trade trovato"}

        tp_events    = df[df["event"].isin(["TP_LONG", "TP_SHORT"])]
        be_events    = df[df["event"].isin(["BE_LONG_HIT", "BE_SHORT_HIT"])]
        hedge_events = df[df["event"].isin(["HEDGE_OPEN_LONG", "HEDGE_OPEN_SHORT"])]
        close_events = df[df["event"].isin(["CLOSE_LONG_KEEP_SHORT", "CLOSE_SHORT_KEEP_LONG"])]

        total_opens  = len(df[df["event"].str.startswith("OPEN_")])
        total_closed = len(tp_events) + len(be_events)

        tp_pnl   = tp_events["pnl_trade"].sum()
        be_pnl   = be_events["pnl_trade"].sum()
        lost_pnl = close_events["pnl_trade"].sum()
        net_pnl  = tp_pnl + be_pnl + lost_pnl

        hedge_rate   = len(hedge_events) / total_opens * 100 if total_opens > 0 else 0
        recovery_rate = len(be_events) / len(hedge_events) * 100 if len(hedge_events) > 0 else 0

        return {
            "trades_opened":        total_opens,
            "tp_direct":            len(tp_events),
            "hedge_activations":    len(hedge_events),
            "hedge_rate_pct":       round(hedge_rate, 1),
            "be_recoveries":        len(be_events),
            "recovery_rate_pct":    round(recovery_rate, 1),
            "pnl_tp_usd":           round(tp_pnl,   2),
            "pnl_be_usd":           round(be_pnl,   2),
            "pnl_lost_legs_usd":    round(lost_pnl, 2),
            "net_pnl_usd":          round(net_pnl,  2),
            "avg_pnl_per_trade_usd": round(net_pnl / total_opens, 2) if total_opens > 0 else 0,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────────────

    def _record(
        self,
        ts:       object,
        event:    str,
        price:    float,
        pnl:      float,
        trade:    HedgeTrade,
        be_target: Optional[float] = None,
    ) -> None:
        self._log.append({
            "timestamp":      ts,
            "event":          event,
            "price":          round(price, 2),
            "pnl_trade":      round(pnl, 2),
            "cumulative_pnl": round(trade.realized_pnl, 2),
            "be_target":      round(be_target, 2) if be_target is not None else None,
            "trade_state":    trade.state.value,
        })
