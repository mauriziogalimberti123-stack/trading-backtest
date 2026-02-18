# Gold Hedge Manager — XAU/USD 1 Minuto

Strumenti per trading manuale sull'oro con strategia di hedging.

---

## Struttura del progetto

```
trading-backtest/
├── indicators/
│   └── gold_hedge_manager.pine    ← Indicatore TradingView (Pine Script v5)
└── backtest/
    ├── hedge_backtest.py           ← Engine di backtest Python
    └── run_example.py              ← Script di esempio con dati sintetici
```

---

## Logica della strategia

```
1. Apri posizione principale (Long o Short) con TP = +$3
2. Piazza stop order contrario a -$3 dall'ingresso (hedge)

   TP colpito prima?  → chiudi tutto, +$3 incassati ✓

   Hedge si attiva?   → hai 2 posizioni aperte in direzioni opposte
                        P&L combinato = sempre -$3 (costante finché entrambe aperte)

3. Con hedge attivo: osserva l'indicatore su TradingView
4. Al segnale EMA cross + RSI → chiudi la gamba perdente

   Matematica breakeven:
     → La gamba superstite deve percorrere esattamente $3 dal prezzo di chiusura
     → BE target = prezzo_chiusura ± $3
```

---

## Indicatore TradingView — `gold_hedge_manager.pine`

### Come installare

1. Apri TradingView → Pine Script Editor
2. Incolla il contenuto di `indicators/gold_hedge_manager.pine`
3. Clicca **Add to chart**

### Come usare

1. Imposta `Ingresso Long` e `Ingresso Short` con i prezzi delle tue posizioni aperte
2. Attiva la spunta **Hedge Attivo**
3. Osserva i segnali freccia sul grafico:
   - **Freccia VERDE** `CHIUDI SHORT` → chiudi lo short, tieni il long, il target BE è la linea tratteggiata verde
   - **Freccia ROSSA** `CHIUDI LONG` → chiudi il long, tieni lo short, il target BE è la linea tratteggiata arancione
4. La tabella in alto a destra mostra P&L live di entrambe le gambe e i due target BE

### Parametri configurabili

| Parametro | Default | Descrizione |
|---|---|---|
| TP / Hedge distanza | 3.0 | USD di distanza per TP e trigger hedge |
| EMA Veloce / Media / Lenta | 3 / 8 / 13 | Periodi per il segnale direzionale |
| RSI Periodo | 7 | Periodo RSI per conferma |
| RSI Soglia Bull / Bear | 52 / 48 | Filtro contesto direzionale |
| Min Body % | 0.50 | Corpo candela minimo per validare il segnale |

### Alert disponibili

- `Chiudi SHORT → Tieni Long`
- `Chiudi LONG → Tieni Short`
- `Qualsiasi Segnale Hedge`

---

## Backtest Python — `hedge_backtest.py`

### Requisiti

```
pip install pandas numpy
```

### Uso rapido (dati sintetici)

```bash
cd backtest
python run_example.py
```

### Uso con dati reali

```python
import pandas as pd
from hedge_backtest import HedgeBacktest

# Carica OHLC 1-minuto da CSV (MetaTrader, ecc.)
df = pd.read_csv("XAUUSD_M1.csv", index_col=0, parse_dates=True)
df.columns = df.columns.str.lower()

bt = HedgeBacktest(tp_usd=3.0, lot_size=1.0)
log = bt.run(df, auto_entry_every=40)

print(bt.summary(log))
log.to_csv("risultati.csv", index=False)
```

### Output statistiche

```
trades_opened          numero totale di trade aperti
tp_direct              quanti hanno colpito il TP direttamente
hedge_activations      quante volte l'hedge si è attivato
hedge_rate_pct         % delle operazioni finite in hedge
be_recoveries          quanti hedge sono stati recuperati a BE
recovery_rate_pct      % di recupero sul totale degli hedge
pnl_tp_usd             profitto dai TP diretti
pnl_be_usd             profitto/perdita dai breakeven
pnl_lost_legs_usd      perdita delle gambe chiuse al segnale
net_pnl_usd            P&L netto totale in USD
avg_pnl_per_trade_usd  media per operazione
```
