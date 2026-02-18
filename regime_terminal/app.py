"""
REGIME TERMINAL — Hidden Markov Model · Market Regime Detection
================================================================

Dark-themed Streamlit dashboard for HMM-based regime trading.

Launch:
    cd regime_terminal
    streamlit run app.py
"""

from __future__ import annotations

import sys
import os

# Ensure local imports work regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd

from data_loader import fetch_ohlcv, TICKERS, PERIODS
from hmm_engine import HMMEngine, BULLISH_REGIMES, BEARISH_REGIMES
from backtester import Backtester, CONFIRMATION_NAMES

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Regime Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark theme matching screenshots
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Global dark theme ────────────────────────────────────── */
    .stApp {
        background-color: #0a0e17;
        color: #e0e0e0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0d1220;
        border-right: 1px solid #1a2235;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label {
        color: #a0a8b8 !important;
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── Card styling ─────────────────────────────────────────── */
    .regime-card {
        background: linear-gradient(145deg, #111827, #0d1220);
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 12px;
    }
    .regime-card-accent {
        background: linear-gradient(145deg, #111827, #0d1220);
        border: 1px solid #1f2937;
        border-left: 4px solid #00ff88;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 12px;
    }

    /* ── Title ─────────────────────────────────────────────────── */
    .main-title {
        font-family: 'Courier New', monospace;
        font-size: 42px;
        font-weight: 800;
        color: #00ff88;
        letter-spacing: 4px;
        margin: 0;
        padding: 0;
        line-height: 1.1;
    }
    .main-subtitle {
        font-family: 'Courier New', monospace;
        font-size: 12px;
        color: #4a5568;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-top: 4px;
    }
    .main-version {
        font-size: 11px;
        color: #2d3748;
        letter-spacing: 1px;
        margin-top: 2px;
    }

    /* ── Signal / Regime cards ────────────────────────────────── */
    .signal-label {
        font-size: 11px;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 4px;
    }
    .signal-value {
        font-size: 32px;
        font-weight: 800;
        line-height: 1.2;
    }
    .signal-sub {
        font-size: 12px;
        color: #6b7280;
        margin-top: 4px;
    }

    /* ── Metric cards ─────────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(145deg, #111827, #0d1220);
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 16px 18px;
        text-align: center;
    }
    .metric-label {
        font-size: 10px;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
    }
    .metric-sub {
        font-size: 11px;
        color: #6b7280;
        margin-top: 2px;
    }

    /* ── Confirmation cards ───────────────────────────────────── */
    .confirm-card {
        border-radius: 8px;
        padding: 12px 14px;
        text-align: center;
        border: 1px solid #1f2937;
    }
    .confirm-pass {
        background: linear-gradient(145deg, #0d2818, #0a1f14);
        border-color: #166534;
    }
    .confirm-fail {
        background: linear-gradient(145deg, #2a1015, #1f0d10);
        border-color: #7f1d1d;
    }
    .confirm-name {
        font-size: 11px;
        color: #9ca3af;
        margin-bottom: 6px;
    }
    .confirm-status {
        font-size: 14px;
        font-weight: 700;
    }

    /* ── Section headers ──────────────────────────────────────── */
    .section-header {
        font-size: 13px;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 3px;
        margin: 30px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #1f2937;
    }

    /* ── Sidebar section ──────────────────────────────────────── */
    .sidebar-section {
        font-size: 11px;
        color: #4a5568;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 20px 0 8px 0;
    }

    /* ── Colors ────────────────────────────────────────────────── */
    .green  { color: #00ff88; }
    .red    { color: #ff4444; }
    .yellow { color: #fbbf24; }
    .blue   { color: #60a5fa; }
    .gray   { color: #6b7280; }
    .white  { color: #f9fafb; }

    /* Fix Streamlit columns gap */
    [data-testid="stHorizontalBlock"] {
        gap: 12px;
    }

    /* Plotly chart background fix */
    .stPlotlyChart {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Configuration
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="sidebar-section">CONFIGURATION</p>', unsafe_allow_html=True)

    ticker = st.selectbox(
        "Asset",
        options=list(TICKERS.keys()),
        format_func=lambda t: f"{t}  —  {TICKERS[t]}",
        index=0,
    )

    period = st.selectbox(
        "Period",
        options=list(PERIODS.keys()),
        format_func=lambda p: PERIODS[p],
        index=2,
    )

    initial_capital = st.number_input(
        "Initial Capital ($)",
        min_value=1_000,
        max_value=10_000_000,
        value=100_000,
        step=10_000,
    )

    st.markdown('<p class="sidebar-section">MODEL</p>', unsafe_allow_html=True)

    n_states = st.select_slider(
        "HMM States",
        options=[3, 5, 7, 9],
        value=7,
    )

    st.markdown('<p class="sidebar-section">STRATEGY</p>', unsafe_allow_html=True)

    leverage = st.select_slider(
        "Leverage",
        options=[1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        value=2.5,
    )

    st.markdown('<p class="sidebar-section">ENTRY</p>', unsafe_allow_html=True)

    required_confirms = st.select_slider(
        "Required Confirmations",
        options=[4, 5, 6, 7, 8],
        value=7,
        help="Minimum votes out of 8 to enter a position",
    )

    st.markdown('<p class="sidebar-section">EXIT</p>', unsafe_allow_html=True)

    st.markdown(
        '<p style="font-size: 12px; color: #9ca3af;">Regime Change Only</p>',
        unsafe_allow_html=True,
    )

    st.markdown('<p class="sidebar-section">MINIMUM HOLD</p>', unsafe_allow_html=True)

    cooldown_hours = st.select_slider(
        "Cooldown (hours)",
        options=[12, 24, 48, 72, 96],
        value=48,
        help="Bars to wait after exit before allowing re-entry",
    )

    st.markdown("---")

    run_btn = st.button(
        "⚡  RUN ANALYSIS",
        use_container_width=True,
        type="primary",
    )

    # Sidebar model summary
    st.markdown("---")
    st.markdown(f"""
    <div style="font-size: 11px; color: #4a5568; line-height: 1.8;">
        <b style="color: #6b7280;">MODEL:</b> {n_states}-State Gaussian HMM<br>
        <b style="color: #6b7280;">STRATEGY:</b> {leverage}x Leveraged Alpha<br>
        <b style="color: #6b7280;">ENTRY:</b> {required_confirms}/8 Confirmations<br>
        <b style="color: #6b7280;">EXIT:</b> Regime Change Only<br>
        <b style="color: #6b7280;">COOLDOWN:</b> {cooldown_hours} Hours
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def render_header():
    """Render the main title block."""
    st.markdown("""
    <div style="margin-bottom: 24px;">
        <p class="main-title">REGIME TERMINAL</p>
        <p class="main-subtitle">HIDDEN MARKOV MODEL · MARKET REGIME DETECTION</p>
        <p class="main-version">v2.0 — Grid-Optimized Leveraged Alpha</p>
    </div>
    """, unsafe_allow_html=True)


def render_signal_card(signal: str, regime_label: str, confidence: float,
                       n_states: int, n_samples: int, price: float, ticker_name: str):
    """Render the Current Signal + Detected Regime cards."""

    # Signal styling
    if "LONG" in signal:
        sig_color = "#00ff88"
        sig_icon = "📈"
        sig_sub = "In position from previous entry" if "HOLDING" in signal else "New entry signal"
    elif signal == "COOLDOWN":
        sig_color = "#fbbf24"
        sig_icon = "⏸"
        sig_sub = "Waiting cooldown period"
    else:
        sig_color = "#ff8800"
        sig_icon = "💵"
        sig_sub = "No position — waiting for entry conditions"

    # Signal display text
    if "HOLDING" in signal:
        sig_line1 = "LONG"
        sig_line2 = "HOLDING POSITION"
    elif "ENTRY" in signal:
        sig_line1 = "LONG"
        sig_line2 = "ENTRY SIGNAL"
    elif signal == "COOLDOWN":
        sig_line1 = "CASH"
        sig_line2 = "COOLDOWN ACTIVE"
    else:
        sig_line1 = "CASH"
        sig_line2 = "NEUTRAL"

    # Regime color
    from hmm_engine import REGIME_COLORS, REGIME_LABELS
    regime_color = sig_color if "Bull" in regime_label else (
        "#ff4444" if "Crash" in regime_label or "Bear" in regime_label else "#888888"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="regime-card-accent">
            <p class="signal-label">CURRENT SIGNAL</p>
            <p class="signal-value" style="color: {sig_color};">{sig_line1}</p>
            <p style="font-size: 13px; color: {sig_color}; font-weight: 600;
                      letter-spacing: 1px; margin-top: -4px;">{sig_line2}</p>
            <p class="signal-sub">{sig_sub}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="regime-card">
            <p class="signal-label">DETECTED REGIME</p>
            <p class="signal-value" style="color: {regime_color};">{regime_label}</p>
            <p style="font-size: 12px; margin-top: 4px;">
                <span style="color: #fbbf24; font-weight: 600;">CONFIDENCE</span>
                <span style="color: #fbbf24; font-weight: 800; font-size: 16px;"> {confidence:.1f}%</span>
            </p>
            <p class="signal-sub">{n_states}-State Gaussian HMM · {n_samples:,} hourly samples</p>
        </div>
        """, unsafe_allow_html=True)


def render_performance(result):
    """Render the 5 performance metric cards."""
    st.markdown('<p class="section-header">PERFORMANCE</p>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)

    # Portfolio Value
    with c1:
        pv_color = "#00ff88" if result.total_return_pct >= 0 else "#ff4444"
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Portfolio Value</p>
            <p class="metric-value" style="color: {pv_color};">${result.final_equity:,.0f}</p>
            <p class="metric-sub" style="color: {pv_color};">
                {'+' if result.total_return_pct >= 0 else ''}{result.total_return_pct}%</p>
        </div>
        """, unsafe_allow_html=True)

    # Alpha
    with c2:
        a_color = "#00ff88" if result.alpha_pct >= 0 else "#ff4444"
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Alpha</p>
            <p class="metric-value" style="color: {a_color};">
                {'+' if result.alpha_pct >= 0 else ''}{result.alpha_pct}%</p>
            <p class="metric-sub">vs Buy & Hold</p>
        </div>
        """, unsafe_allow_html=True)

    # Sharpe Ratio
    with c3:
        sh_color = "#00ff88" if result.sharpe_ratio > 1.0 else (
            "#fbbf24" if result.sharpe_ratio > 0.5 else "#ff4444")
        delta_sh = result.sharpe_ratio - result.bh_sharpe
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Sharpe Ratio</p>
            <p class="metric-value" style="color: {sh_color};">{result.sharpe_ratio:.2f}</p>
            <p class="metric-sub">{'+' if delta_sh >= 0 else ''}{delta_sh:.2f} vs B&H</p>
        </div>
        """, unsafe_allow_html=True)

    # Win Rate
    with c4:
        wr_color = "#00ff88" if result.win_rate_pct >= 50 else "#fbbf24"
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Win Rate</p>
            <p class="metric-value" style="color: {wr_color};">{result.win_rate_pct:.0f}%</p>
            <p class="metric-sub">{result.n_trades} round trips</p>
        </div>
        """, unsafe_allow_html=True)

    # Max Drawdown
    with c5:
        dd_color = "#ff4444" if result.max_drawdown_pct < -40 else (
            "#fbbf24" if result.max_drawdown_pct < -20 else "#00ff88")
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Max Drawdown</p>
            <p class="metric-value" style="color: {dd_color};">{result.max_drawdown_pct:.1f}%</p>
            <p class="metric-sub">B&H: {result.bh_max_drawdown_pct:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)


def render_price_chart(df: pd.DataFrame, regimes: np.ndarray, regime_result, warmup: int):
    """Price chart with regime overlay as background colors."""
    st.markdown('<p class="section-header">PRICE CHART WITH REGIME OVERLAY</p>', unsafe_allow_html=True)

    fig = go.Figure()

    # Regime background coloring (using vertical rectangles)
    offset = len(df) - len(regimes)
    full_regimes = np.zeros(len(df), dtype=int)
    full_regimes[offset:] = regimes

    # Group consecutive same-regime bars into blocks
    dates = df.index.tolist()
    i = warmup
    while i < len(df):
        regime = int(full_regimes[i])
        j = i
        while j < len(df) and int(full_regimes[j]) == regime:
            j += 1
        color = regime_result.color_map.get(regime, "#333333")
        fig.add_vrect(
            x0=dates[i], x1=dates[min(j, len(df) - 1)],
            fillcolor=color, opacity=0.06,
            layer="below", line_width=0,
        )
        i = j

    # Price line
    fig.add_trace(go.Scatter(
        x=df.index, y=df["close"],
        mode="lines",
        line=dict(color="#60a5fa", width=1.5),
        name="Close",
    ))

    # EMA overlays
    ema50 = df["close"].ewm(span=50, adjust=False).mean()
    ema200 = df["close"].ewm(span=200, adjust=False).mean()
    fig.add_trace(go.Scatter(
        x=df.index, y=ema50,
        mode="lines",
        line=dict(color="#fbbf24", width=1, dash="dot"),
        name="EMA 50",
        opacity=0.6,
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=ema200,
        mode="lines",
        line=dict(color="#f472b6", width=1, dash="dot"),
        name="EMA 200",
        opacity=0.6,
    ))

    fig.update_layout(
        height=420,
        plot_bgcolor="#0a0e17",
        paper_bgcolor="#0a0e17",
        font=dict(color="#6b7280", size=10),
        xaxis=dict(gridcolor="#1a2235", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="#1a2235", showgrid=True, zeroline=False,
                   title="Price ($)", titlefont=dict(size=11)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(size=10),
        ),
        margin=dict(l=60, r=20, t=30, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_equity_curve(df: pd.DataFrame, result, warmup: int):
    """Equity curve: strategy vs buy & hold."""
    st.markdown('<p class="section-header">EQUITY CURVE</p>', unsafe_allow_html=True)

    fig = go.Figure()

    dates = df.index[warmup:]
    strat = result.equity_curve[warmup:]
    bh = result.bh_curve[warmup:]

    fig.add_trace(go.Scatter(
        x=dates, y=strat,
        mode="lines",
        line=dict(color="#00ff88", width=2),
        name="Strategy",
        fill="tozeroy",
        fillcolor="rgba(0, 255, 136, 0.05)",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=bh,
        mode="lines",
        line=dict(color="#6b7280", width=1.5, dash="dash"),
        name="Buy & Hold",
    ))

    # Mark trades
    for trade in result.trades:
        if trade.entry_time is not None:
            fig.add_vline(x=trade.entry_time, line_dash="dot",
                          line_color="rgba(0,255,136,0.3)", line_width=1)
        if trade.exit_time is not None:
            fig.add_vline(x=trade.exit_time, line_dash="dot",
                          line_color="rgba(255,68,68,0.3)", line_width=1)

    fig.update_layout(
        height=350,
        plot_bgcolor="#0a0e17",
        paper_bgcolor="#0a0e17",
        font=dict(color="#6b7280", size=10),
        xaxis=dict(gridcolor="#1a2235", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="#1a2235", showgrid=True, zeroline=False,
                   title="Equity ($)", titlefont=dict(size=11)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(size=10),
        ),
        margin=dict(l=60, r=20, t=30, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_confirmations(confirms: dict[str, bool], votes: int, required: int):
    """Render the 8 confirmation vote cards."""
    st.markdown(
        f'<p class="section-header">CONFIRMATION BREAKDOWN  —  '
        f'{votes}/{8} votes  (need {required})</p>',
        unsafe_allow_html=True,
    )

    cols = st.columns(8)
    for i, (name, passed) in enumerate(confirms.items()):
        css_class = "confirm-pass" if passed else "confirm-fail"
        icon = "✓" if passed else "✗"
        status_color = "#00ff88" if passed else "#ff4444"
        with cols[i % 8]:
            st.markdown(f"""
            <div class="confirm-card {css_class}">
                <p class="confirm-name">{name}</p>
                <p class="confirm-status" style="color: {status_color};">{icon} {'PASS' if passed else 'FAIL'}</p>
            </div>
            """, unsafe_allow_html=True)


def render_trade_log(trades):
    """Render recent trade log table."""
    if not trades:
        return

    st.markdown('<p class="section-header">TRADE LOG</p>', unsafe_allow_html=True)

    rows = []
    for t in trades[-20:]:
        rows.append({
            "Entry Time": str(t.entry_time)[:16] if t.entry_time else "",
            "Exit Time": str(t.exit_time)[:16] if t.exit_time else "",
            "Entry $": f"{t.entry_price:,.2f}",
            "Exit $": f"{t.exit_price:,.2f}" if t.exit_price else "",
            "P&L %": f"{t.pnl_pct:+.1f}%",
            "Reason": t.exit_reason,
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


def render_initial_state():
    """Show placeholder UI before analysis is run."""
    render_header()

    st.markdown("""
    <div class="regime-card" style="text-align: center; padding: 60px;">
        <p style="font-size: 48px; margin-bottom: 16px;">📊</p>
        <p style="font-size: 18px; color: #6b7280; letter-spacing: 1px;">
            Configure parameters in the sidebar and click
        </p>
        <p style="font-size: 20px; color: #00ff88; font-weight: 700;
                  letter-spacing: 2px; margin-top: 8px;">
            ⚡ RUN ANALYSIS
        </p>
        <p style="font-size: 13px; color: #4a5568; margin-top: 12px;">
            The HMM will train on historical data and detect market regimes
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main app logic
# ─────────────────────────────────────────────────────────────────────────────

def run_analysis():
    """Execute the full pipeline: fetch → train HMM → backtest → display."""

    with st.spinner("Fetching market data..."):
        try:
            df = fetch_ohlcv(ticker, period=period, interval="1h")
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            return

    with st.spinner(f"Training {n_states}-State Gaussian HMM on {len(df):,} samples..."):
        engine = HMMEngine(n_states=n_states)
        try:
            regime_result = engine.train(df)
        except Exception as e:
            st.error(f"HMM training failed: {e}")
            return

    with st.spinner("Running backtest..."):
        bt = Backtester(
            leverage=leverage,
            required_confirms=required_confirms,
            cooldown_bars=cooldown_hours,
            initial_capital=initial_capital,
        )
        try:
            result = bt.run(df, regime_result.states)
        except Exception as e:
            st.error(f"Backtest failed: {e}")
            return

    # Store results in session state
    st.session_state["df"] = df
    st.session_state["regime_result"] = regime_result
    st.session_state["backtest_result"] = result
    st.session_state["analysis_done"] = True


# ─────────────────────────────────────────────────────────────────────────────
# Render
# ─────────────────────────────────────────────────────────────────────────────

if run_btn:
    run_analysis()

if st.session_state.get("analysis_done"):
    df = st.session_state["df"]
    regime_result = st.session_state["regime_result"]
    result = st.session_state["backtest_result"]
    warmup = max(200, len(df) - len(regime_result.states))

    render_header()

    # Current signal + regime
    current_label = regime_result.label_map[regime_result.current_regime]
    render_signal_card(
        signal=result.current_signal,
        regime_label=current_label,
        confidence=regime_result.current_confidence * 100,
        n_states=regime_result.n_states,
        n_samples=regime_result.n_samples,
        price=df.iloc[-1]["close"],
        ticker_name=ticker,
    )

    render_performance(result)
    render_price_chart(df, regime_result.states, regime_result, warmup)
    render_equity_curve(df, result, warmup)
    render_confirmations(
        result.current_confirmations,
        result.current_votes,
        required_confirms,
    )
    render_trade_log(result.trades)

    # Footer info
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; margin-top: 30px;
                border-top: 1px solid #1f2937;">
        <p style="font-size: 11px; color: #374151; letter-spacing: 1px;">
            REGIME TERMINAL v2.0 · {ticker} · {PERIODS.get(period, period)} ·
            {n_states}-State HMM · {leverage}x Leverage ·
            {required_confirms}/8 Confirmations · {cooldown_hours}h Cooldown
        </p>
        <p style="font-size: 10px; color: #1f2937; margin-top: 4px;">
            Not financial advice. Past performance does not guarantee future results.
        </p>
    </div>
    """, unsafe_allow_html=True)

else:
    render_initial_state()
