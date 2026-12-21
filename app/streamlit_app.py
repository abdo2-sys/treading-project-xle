import json
import math
import sqlite3
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import load_frozen_data
from src.features import build_causal_features, scale_features_causal
from src.live import forecast_latest, normalize_market, read_config
from src.risk import compute_garch_risk_metrics
from src.portfolio_storage import PortfolioStore, empty_portfolio, safe_number
from src.portfolio_report import create_portfolio_pdf
from src.strategy import (
    compute_strategy_metrics,
    get_latest_trading_action,
    run_strategy_backtest,
)

# ==============================================================================
# CONFIGURATION DE LA PAGE & STYLE VISUEL
# ==============================================================================
st.set_page_config(
    page_title="XLE Trading Assistant : Investir sans Stress",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background-color: #f4f6f9; }
    .hero-banner {
        background: linear-gradient(90deg, #1e293b 0%, #334155 100%);
        color: white;
        padding: 1.4rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .card-box {
        background-color: white;
        padding: 1.4rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }
    .action-buy {
        background-color: #16a34a;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    .action-sell {
        background-color: #dc2626;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    .action-cash {
        background-color: #475569;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CHARGEMENT DES DONNÉES ET DES MODÈLES (SOCLE GELÉ + MISE À JOUR TEMPS RÉEL)
# ==============================================================================
@st.cache_data
def load_default_pipeline_outputs():
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    df_d03 = pd.read_parquet("data/processed/d03_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")

    merged = df_d05.join(df_d03[["pred_arima", "pred_sarimax"]], how="inner")
    merged = merged.join(
        df_d04[["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]],
        how="inner",
    )
    with open("reports/D05_ml_dl/d05_feature_importance.json", "r", encoding="utf-8") as f:
        feat_imp = json.load(f)

    return df_data, merged, feat_imp


@st.cache_data(ttl=3600, show_spinner="Téléchargement et nouvelle prévision XLE…")
def load_live_updated_pipeline(model_col):
    """Télécharge une série cohérente, puis prédit réellement t+1."""
    cfg = read_config("configs/data_config.yaml")
    live_raw = yf.download(
        ["XLE", "SPY"], start=cfg["splits"]["train_start"], interval="1d",
        auto_adjust=True, group_by="column", progress=False,
    )
    df = normalize_market(live_raw, cfg["splits"])
    age = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize() - df.index[-1]
    if age.days > 5:
        raise ValueError(f"Données de marché trop anciennes ({df.index[-1]:%Y-%m-%d}).")
    row, importance = forecast_latest(df, model_col)
    return df, row, importance


@st.cache_data(ttl=300, show_spinner=False)
def load_xle_market_prices():
    """Cours non ajustés de Yahoo; la séance du jour peut être en cours."""
    prices = yf.Ticker("XLE").history(
        period="1mo", interval="1d", auto_adjust=False, prepost=False,
    )
    if prices.empty or "Close" not in prices.columns:
        raise ValueError("Yahoo Finance n'a renvoyé aucun cours XLE.")
    close = pd.to_numeric(prices["Close"], errors="coerce")
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close = close[np.isfinite(close) & (close > 0)]
    if close.empty:
        raise ValueError("Aucun cours XLE valide.")
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()
    close = close.loc[close.index <= today]
    if close.empty or (today - close.index[-1]).days > 5:
        raise ValueError("Le dernier cours XLE disponible est trop ancien.")
    return close, now


def show_money(value, decimals=2):
    """Ne pas présenter une estimation historique comme une valeur actuelle."""
    return f"{value:,.{decimals}f} $" if np.isfinite(value) else "Indisponible"


# ==============================================================================
# VALORISATION DES POSITIONS VIRTUELLES : P&L LATENT ET RÉALISÉ
# ==============================================================================
def calculate_position_pnl(shares, cost_basis, market_price):
    """Coût moyen pondéré, acquisition frais inclus; valorisation au dernier cours."""
    shares, cost_basis = float(shares), float(cost_basis)
    if shares <= 0:
        return {"average_price": None, "market_value": 0.0, "unrealized": 0.0, "return_pct": None}
    average = cost_basis / shares if cost_basis > 0 else None
    if market_price is None or not np.isfinite(market_price) or market_price <= 0:
        return {"average_price": average, "market_value": None, "unrealized": None, "return_pct": None}
    market_value = shares * float(market_price)
    unrealized = market_value - cost_basis if cost_basis > 0 else None
    return {
        "average_price": average, "market_value": market_value,
        "unrealized": unrealized,
        "return_pct": 100 * unrealized / cost_basis if unrealized is not None else None,
    }


def render_position_pnl(shares, cost_basis, market_price, market_date,
                        realized_pnl=None, legacy_estimate=False):
    """Suivi de la position, indépendant des signaux prédictifs."""
    if shares <= 0 and realized_pnl is None:
        return
    st.markdown("#### Performance de mes parts XLE")
    if realized_pnl is not None:
        st.metric("Gain / perte réalisé(e) sur les ventes", f"{realized_pnl:+,.2f} $")
    if shares <= 0:
        st.caption("Aucune part détenue : ni gain ni perte latente.")
        return
    pnl = calculate_position_pnl(shares, cost_basis, market_price)
    c1, c2, c3 = st.columns(3)
    c1.metric("Prix moyen payé (frais inclus)",
              f"{pnl['average_price']:.2f} $" if pnl["average_price"] is not None else "Indisponible")
    c2.metric("Dernière valeur de la position",
              f"{pnl['market_value']:,.2f} $" if pnl["market_value"] is not None else "Indisponible",
              f"{shares:.6f} parts", delta_color="off")
    c3.metric("Gain / perte latent(e)",
              f"{pnl['unrealized']:+,.2f} $" if pnl["unrealized"] is not None else "Indisponible",
              f"{pnl['return_pct']:+.2f} %" if pnl["return_pct"] is not None else None)
    st.caption(f"Coût des parts encore détenues : {cost_basis:,.2f} $ (frais d'achat inclus).")
    if pnl["unrealized"] is None:
        st.warning("Gain/perte latent(e) indisponible sans cours XLE et prix d'acquisition valides.")
    elif pnl["unrealized"] > 0.005:
        st.success(f"Votre position affiche un gain latent de {pnl['unrealized']:,.2f} $.")
    elif pnl["unrealized"] < -0.005:
        st.warning(f"Votre position affiche une perte latente de {abs(pnl['unrealized']):,.2f} $.")
    else:
        st.info("Votre position est proche de son prix de revient.")
    if market_date is not None:
        st.caption(f"Dernière cotation XLE disponible : {market_date:%d/%m/%Y} (Yahoo Finance, potentiellement différée).")
    st.caption("Gain/perte latent(e) : variation non encaissée. Les frais d'une vente future ne sont pas encore déduits.")
    if legacy_estimate:
        st.caption("Historique avancé antérieur à cette mise à jour : prix de revient reconstitué à titre estimatif.")


def refresh_position_quote(initial_checked_at):
    """À chaque nouvelle consultation de cotation, rafraîchir toute la page."""
    try:
        _, checked_at = load_xle_market_prices()
    except Exception:
        if initial_checked_at is not None:
            st.rerun()
        return
    if initial_checked_at is None or checked_at != initial_checked_at:
        st.rerun()


def attach_position_autorefresh(page, live_mode, uploaded, shares, checked_at):
    if (
        live_mode and uploaded is None
        and page in {"1. Recommandation du Jour", "2. Mon Portefeuille & Performance", "4. Alertes & Explorateur de Risque"}
    ):
        if hasattr(st, "fragment"):
            st.caption("Suivi du portefeuille et des alertes : actualisation toutes les 5 minutes pendant l'utilisation.")
            st.fragment(run_every=300)(refresh_position_quote)(checked_at)
        else:
            st.caption("Actualisez le cours avec le bouton « Actualiser les données et la prévision ».")


def calculate_advanced_rebalance(cash, shares, cost_basis, target_value, price, fee_rate):
    """Réallocation Long-Only selon le prix de revient moyen pondéré."""
    cash, shares, cost_basis, target_value, price, fee_rate = map(
        float, (cash, shares, cost_basis, target_value, price, fee_rate)
    )
    if not all(math.isfinite(v) for v in (cash, shares, cost_basis, target_value, price, fee_rate)):
        raise ValueError("Valeurs de réallocation non finies.")
    if min(cash, shares, cost_basis, target_value) < 0 or price <= 0 or not 0 <= fee_rate < 1:
        raise ValueError("Réallocation Long-Only invalide.")
    current_value = shares * price
    # Préserver le contrôle de cash du mode avancé, frais compris.
    target_value = min(target_value, current_value + cash / (1 + fee_rate))
    delta = target_value - current_value
    fee = abs(delta) * fee_rate
    realized = 0.0
    if delta > 1e-9:
        basis = cost_basis + delta + fee
        action = "ACHAT"
    elif delta < -1e-9:
        removed_basis = cost_basis * min(1.0, -delta / current_value)
        basis = max(0.0, cost_basis - removed_basis)
        realized = -delta - fee - removed_basis
        action = "VENTE"
    else:
        return {"cash": cash, "shares": shares, "cost_basis": cost_basis,
                "realized": 0.0, "fee": 0.0, "action": "AUCUNE", "amount": 0.0}
    new_shares = target_value / price
    if new_shares <= 1e-9:
        new_shares, basis = 0.0, 0.0
    return {
        "cash": max(0.0, cash - delta - fee), "shares": new_shares,
        "cost_basis": basis, "realized": realized, "fee": fee,
        "action": action, "amount": abs(delta),
    }


def sync_advanced_wallet(wallet):
    st.session_state["advanced_wallet"] = wallet
    st.session_state["cash_balance"] = wallet["cash"]
    st.session_state["shares_held"] = wallet["shares"]
    st.session_state["advanced_cost_basis"] = wallet["cost_basis"]
    st.session_state["advanced_initial_capital"] = wallet["deposits"]
    st.session_state["advanced_realized_pnl"] = wallet["realized_pnl"]
    st.session_state["advanced_basis_estimated"] = wallet["legacy_estimate"]
    st.session_state["trade_history"] = wallet["history"]
    st.session_state["entry_price"] = wallet["cost_basis"] / wallet["shares"] if wallet["shares"] > 0 else 0.0


def commit_advanced_rebalance(target_value, price, market_date, signal, decision_id=None):
    wallet = st.session_state["advanced_wallet"]
    old_shares = wallet["shares"]
    result = calculate_advanced_rebalance(
        wallet["cash"], old_shares, wallet["cost_basis"], target_value, price,
        st.session_state["tx_bps"] / 10000.0,
    )
    if result["action"] == "AUCUNE":
        return False
    updated = {**wallet, "cash": result["cash"], "shares": result["shares"],
               "cost_basis": result["cost_basis"],
               "realized_pnl": wallet["realized_pnl"] + result["realized"]}
    event = {
        "Date": pd.Timestamp.now(tz="UTC").isoformat(),
        "Action": result["action"], "Signal": signal, "Opération": result["action"],
        "Prix XLE ($)": float(price), "Séance du cours": market_date.strftime("%Y-%m-%d"),
        "Montant Investi ($)": round(result["shares"] * price, 2),
        "Montant opération ($)": round(result["amount"], 2),
        "Quantité XLE": abs(result["shares"] - old_shares),
        "Parts après": result["shares"], "Frais ($)": round(result["fee"], 2),
        "Cash après ($)": result["cash"], "P&L réalisé ($)": result["realized"],
    }
    saved = get_portfolio_store().commit("advanced", wallet["revision"], updated,
                                        [event], price=price, date=market_date, decision_id=decision_id)
    sync_advanced_wallet(saved)
    return True


# ==============================================================================
# PAGE 5 : TABLEAU DE BORD DU MARCHÉ XLE (indépendant des modèles)
# ==============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def load_dashboard_history(period="1mo", interval="1d"):
    """Cotations OHLCV non ajustées, directement issues de Yahoo Finance."""
    data = yf.Ticker("XLE").history(
        period=period, interval=interval, auto_adjust=False, prepost=False,
    )
    required = ["Open", "High", "Low", "Close", "Volume"]
    if data.empty or not set(required).issubset(data.columns):
        raise ValueError("Yahoo Finance ne fournit pas de données OHLCV.")
    data = data[required].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(data.index)
    if idx.tz is None:
        idx = idx.tz_localize("America/New_York")
    else:
        idx = idx.tz_convert("America/New_York")
    data.index = idx
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data.loc[
        (data[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (data["Volume"] >= 0)
        & (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1))
        & (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
    ]
    now = pd.Timestamp.now(tz="America/New_York")
    data = data.loc[data.index <= now]
    if data.empty:
        raise ValueError("Aucune cotation exploitable.")
    return data, now


def market_chart(data, interval, chart_type, show_ma):
    """Graphique de trading interactif : cours et volumes alignés."""
    green, red, blue = "#2DD4BF", "#FB7185", "#60A5FA"
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.045,
        row_heights=[0.76, 0.24],
    )
    # Horaires présentés en heure locale de New York.
    x = data.index.tz_localize(None)
    if chart_type == "Chandeliers":
        fig.add_trace(
            go.Candlestick(
                x=x, open=data["Open"], high=data["High"],
                low=data["Low"], close=data["Close"], name="XLE",
                increasing_line_color=green, increasing_fillcolor=green,
                decreasing_line_color=red, decreasing_fillcolor=red,
            ), row=1, col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x, y=data["Close"], name="Cours XLE",
                mode="lines", line=dict(color=blue, width=2.3),
                hovertemplate="%{y:.2f} USD<extra></extra>",
            ), row=1, col=1,
        )
    if show_ma and len(data) >= 20:
        fig.add_trace(
            go.Scatter(
                x=x, y=data["Close"].rolling(20).mean(),
                mode="lines", name="MM20 (20 bougies)",
                line=dict(color="#F5C451", width=1.6),
                hovertemplate="%{y:.2f} USD<extra>MM20</extra>",
            ), row=1, col=1,
        )
    colors = np.where(data["Close"] >= data["Open"], green, red)
    fig.add_trace(
        go.Bar(
            x=x, y=data["Volume"], name="Volume",
            marker_color=colors, opacity=0.75,
            hovertemplate="%{y:,.0f} parts<extra>Volume</extra>",
        ), row=2, col=1,
    )
    breaks = [dict(bounds=["sat", "mon"])]
    if interval in {"5m", "15m"}:
        breaks.append(dict(bounds=[16, 9.5], pattern="hour"))
    fig.update_xaxes(
        rangeslider_visible=False, rangebreaks=breaks,
        gridcolor="#1E293B", showgrid=True,
        tickfont=dict(color="#94A3B8"),
        showspikes=True, spikemode="across", spikecolor="#64748B",
    )
    fig.update_yaxes(
        title_text="USD", side="right", gridcolor="#1E293B",
        tickprefix="$", tickformat=".2f", row=1, col=1,
    )
    fig.update_yaxes(
        title_text="Volume", side="right", gridcolor="#1E293B",
        tickformat="~s", row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A", plot_bgcolor="#0F172A",
        font=dict(color="#CBD5E1", family="Arial"),
        height=560, margin=dict(l=20, r=25, t=45, b=20),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        hovermode="x unified", dragmode="zoom", bargap=0.12,
        uirevision=f"xle-{interval}-{len(data)}",
    )
    return fig


def render_xle_market_dashboard():
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background:#0F172A; color:#E2E8F0;
            border:1px solid #253349; border-radius:12px;
            padding:14px 16px; min-height:100px;
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricValue"] { color:#F1F5F9 !important; }
        </style>
        """, unsafe_allow_html=True,
    )
    title_col, button_col = st.columns([4, 1])
    with title_col:
        st.subheader("XLE · Marché énergétique américain")
        st.caption("NYSE Arca · USD · Yahoo Finance")
    with button_col:
        refresh = st.button("↻ Actualiser", key="market_refresh", use_container_width=True)
    if refresh:
        load_dashboard_history.clear()
        load_xle_market_prices.clear()
        load_benchmark_prices.clear()

    show_market_calendar()

    # Les indicateurs de séance restent quotidiens, quelle que soit la période du graphique.
    try:
        daily, retrieved_at = load_dashboard_history("1mo", "1d")
        latest = daily.iloc[-1]
        session_date = daily.index[-1]
        if (retrieved_at.normalize() - session_date.normalize()).days > 5:
            raise ValueError("La dernière cotation est trop ancienne.")
    except Exception as exc:
        st.error("Cotations du marché indisponibles. Aucun cours fictif n'est affiché.")
        st.caption(f"{type(exc).__name__}: {exc}")
        return

    previous_close = float(daily["Close"].iloc[-2]) if len(daily) >= 2 else None
    price = float(latest["Close"])
    change = price - previous_close if previous_close is not None else None
    change_pct = change / previous_close * 100 if previous_close else None
    delta = f"{change:+.2f} $ ({change_pct:+.2f} %)" if change_pct is not None else None

    m1, m2, m3, m4, m5 = st.columns([1.5, 1, 1, 1, 1.15])
    m1.metric("Dernier cours", f"{price:,.2f} $", delta)
    m2.metric("Ouverture", f"{latest['Open']:.2f} $")
    m3.metric("Plus haut", f"{latest['High']:.2f} $")
    m4.metric("Plus bas", f"{latest['Low']:.2f} $")
    m5.metric("Volume de séance", f"{latest['Volume']:,.0f}")
    st.caption(
        f"Séance du {session_date:%d/%m/%Y} · "
        f"Données consultées le {retrieved_at:%d/%m/%Y à %H:%M} (New York). "
        "Le cours peut être différé et la séance encore en cours."
    )

    ranges = {
        "1 séance": ("5d", "5m"),
        "5 séances": ("5d", "15m"),
        "1 mois": ("1mo", "1d"),
        "3 mois": ("3mo", "1d"),
        "6 mois": ("6mo", "1d"),
        "1 an": ("1y", "1d"),
        "5 ans": ("5y", "1wk"),
    }
    col_range, col_display, col_ma = st.columns([3.4, 1.7, 1])
    with col_range:
        selected = st.radio(
            "Période", list(ranges), index=2, horizontal=True,
            key="market_period",
        )
    with col_display:
        chart_type = st.radio(
            "Graphique", ["Chandeliers", "Courbe"], horizontal=True,
            key="market_chart_type",
        )
    with col_ma:
        show_ma = st.toggle("Moyenne mobile 20", value=False, key="market_ma")

    period, interval = ranges[selected]
    try:
        if (period, interval) == ("1mo", "1d"):
            chart_data = daily
        else:
            chart_data, _ = load_dashboard_history(period, interval)
        if selected == "1 séance":
            dates = chart_data.index.normalize()
            chart_data = chart_data.loc[dates == dates[-1]]
        if chart_data.empty:
            raise ValueError("Aucune bougie disponible pour cette période.")
        st.plotly_chart(
            market_chart(chart_data, interval, chart_type, show_ma),
            use_container_width=True,
            config={"displaylogo": False, "scrollZoom": True},
            key="market_price_chart",
        )
        st.caption("Chandeliers et volumes non ajustés pour les dividendes ; horaires en heure de New York.")
    except Exception as exc:
        st.warning("Le graphique sélectionné est momentanément indisponible.")
        st.caption(f"{type(exc).__name__}: {exc}")
        return

    st.markdown("#### Dernières cotations")
    recent = chart_data.tail(10).iloc[::-1].copy()
    date_label = "Date / heure (New York)" if interval in {"5m", "15m"} else "Séance"
    date_format = "%d/%m/%Y %H:%M" if interval in {"5m", "15m"} else "%d/%m/%Y"
    recent.index = recent.index.strftime(date_format)
    recent.index.name = date_label
    recent = recent.rename(columns={
        "Open": "Ouverture", "High": "Plus haut", "Low": "Plus bas",
        "Close": "Dernier cours", "Volume": "Volume",
    })
    st.dataframe(
        recent.style.format({
            "Ouverture": "{:.2f} $", "Plus haut": "{:.2f} $",
            "Plus bas": "{:.2f} $", "Dernier cours": "{:.2f} $",
            "Volume": "{:,.0f}",
        }),
        use_container_width=True,
    )
    st.download_button(
        "Exporter les cotations OHLCV (CSV)",
        chart_data.to_csv(index_label="Date / heure (NY)").encode("utf-8-sig"),
        "cotations_XLE.csv", "text/csv", key="download_market_ohlcv",
    )
    render_market_comparison()


# ==============================================================================
# COMPLÉMENTS : COMPARAISON DE MARCHÉ, CALENDRIER ET AUDIT DES PRÉVISIONS
# ==============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def load_benchmark_prices(period):
    """Clôtures ajustées XLE/SPY alignées sur leurs séances communes."""
    series = []
    for symbol in ("XLE", "SPY"):
        frame = yf.Ticker(symbol).history(
            period=period, interval="1d", auto_adjust=True, prepost=False,
        )
        if frame.empty or "Close" not in frame:
            raise ValueError(f"Aucun cours ajusté pour {symbol}.")
        values = pd.to_numeric(frame["Close"], errors="coerce").rename(symbol)
        idx = pd.DatetimeIndex(values.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        values.index = idx.normalize()
        values = values.loc[~values.index.duplicated(keep="last")].sort_index()
        values = values.loc[np.isfinite(values) & (values > 0)]
        series.append(values)
    aligned = pd.concat(series, axis=1, join="inner").dropna()
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    aligned = aligned.loc[aligned.index <= today]
    if len(aligned) < 2:
        raise ValueError("Pas assez de séances communes pour la comparaison.")
    if (today - aligned.index[-1]).days > 5:
        raise ValueError("Les données de comparaison sont trop anciennes.")
    return aligned


def show_market_calendar():
    """Calendrier régulier NYSE indicatif, incluant jours fériés et clôtures anticipées."""
    try:
        import pandas_market_calendars as mcal
    except ImportError:
        st.info("Calendrier des séances : installez pandas_market_calendars pour afficher les horaires.")
        return
    try:
        now = pd.Timestamp.now(tz="America/New_York")
        cal = mcal.get_calendar("NYSE")
        schedule = cal.schedule(start_date=now.date(), end_date=(now + pd.Timedelta(days=15)).date())
        today = pd.Timestamp(now.date())
        now_utc = now.tz_convert("UTC")
        is_open = False
        status = "Fermé selon le calendrier"
        detail = "Pas de séance régulière aujourd'hui."
        if today in schedule.index:
            row = schedule.loc[today]
            is_open = row["market_open"] <= now_utc < row["market_close"]
            status = "Ouvert selon le calendrier" if is_open else "Fermé selon le calendrier"
            start = row["market_open"].tz_convert("America/New_York")
            end = row["market_close"].tz_convert("America/New_York")
            detail = f"Séance régulière : {start:%H:%M} – {end:%H:%M} (New York)."
        st.markdown(f"**{'🟢' if is_open else '⚪'} {status}** · {detail}")
        upcoming = schedule.loc[schedule["market_close"] > now_utc].head(5).copy()
        upcoming["Ouverture (NY)"] = upcoming["market_open"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
        upcoming["Clôture (NY)"] = upcoming["market_close"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
        upcoming.index = upcoming.index.strftime("%d/%m/%Y")
        upcoming.index.name = "Date"
        with st.expander("Calendrier indicatif des prochaines séances"):
            st.dataframe(upcoming[["Ouverture (NY)", "Clôture (NY)"]], use_container_width=True)
            st.caption("Calendrier NYSE de pandas_market_calendars ; horaires réguliers indicatifs, sans information sur les interruptions exceptionnelles de XLE.")
    except Exception as exc:
        st.caption(f"Calendrier indisponible : {exc}")


def render_market_comparison():
    st.divider()
    st.subheader("XLE face au S&P 500 (SPY)")
    st.caption("Performance des deux ETF sur leurs séances communes, à partir de clôtures ajustées des distributions et fractionnements.")
    ranges = {"1 mois": "1mo", "3 mois": "3mo", "6 mois": "6mo", "1 an": "1y", "5 ans": "5y"}
    selected = st.radio("Période de comparaison", list(ranges), index=2, horizontal=True, key="benchmark_period")
    try:
        prices = load_benchmark_prices(ranges[selected])
        normalized = 100 * prices / prices.iloc[0]
        returns = normalized.iloc[-1] - 100
        a, b, c = st.columns(3)
        a.metric("XLE — variation ajustée", f"{returns['XLE']:+.2f} %")
        b.metric("SPY — variation ajustée", f"{returns['SPY']:+.2f} %")
        c.metric("Écart XLE − SPY", f"{returns['XLE'] - returns['SPY']:+.2f} pts")
        fig = go.Figure()
        for name, color in [("XLE", "#2DD4BF"), ("SPY", "#60A5FA")]:
            fig.add_trace(go.Scatter(x=normalized.index, y=normalized[name], name=name,
                                     mode="lines", line=dict(color=color, width=2.5),
                                     hovertemplate="%{y:.2f}<extra>" + name + "</extra>"))
        fig.add_hline(y=100, line_dash="dot", line_color="#64748B")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0F172A", plot_bgcolor="#0F172A",
                          height=365, margin=dict(l=20, r=20, t=30, b=20),
                          legend=dict(orientation="h", y=1.05), hovermode="x unified",
                          yaxis_title="Indice base 100", xaxis_title="Séance")
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False}, key="benchmark_chart")
        st.caption(f"Base 100 au {prices.index[0]:%d/%m/%Y} · dernière séance disponible : {prices.index[-1]:%d/%m/%Y}. La dernière séance peut être en cours.")
        st.download_button("Exporter la comparaison XLE / SPY (CSV)",
                           normalized.to_csv(index_label="Date").encode("utf-8-sig"),
                           "comparaison_XLE_SPY.csv", "text/csv", key="download_benchmark")
    except Exception as exc:
        st.warning(f"Comparaison indisponible : {exc}")


def build_forecast_audit(merged, market, model, split):
    """Une ligne du pipeline datée t prédit le rendement log de t+1."""
    data = merged.loc[merged["split"] == split, [model, "actual_next_ret"]].copy()
    data = data.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    data = data.sort_index()
    if data.empty:
        return pd.DataFrame()
    data.index = pd.DatetimeIndex(data.index).tz_localize(None).normalize()
    data = data.loc[~data.index.duplicated(keep="last")]
    out = pd.DataFrame(index=data.index)
    out.index.name = "Date de prévision (t)"
    out["Rendement prévu (%)"] = 100 * np.expm1(data[model])
    out["Rendement réel (%)"] = 100 * np.expm1(data["actual_next_ret"])
    out["Erreur (points %)"] = out["Rendement prévu (%)"] - out["Rendement réel (%)"]
    close = pd.to_numeric(market["XLE_Close"], errors="coerce").copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.loc[~close.index.duplicated(keep="last")].sort_index()
    session_dates = pd.Series(close.index, index=close.index).shift(-1)
    out["Séance cible (t+1)"] = session_dates.reindex(out.index)
    out["Cours ajusté prédit ($)"] = close.reindex(out.index) * np.exp(data[model])
    out["Cours ajusté réel ($)"] = close.shift(-1).reindex(out.index)
    return out.replace([np.inf, -np.inf], np.nan).dropna(subset=["Rendement prévu (%)", "Rendement réel (%)"])


def render_forecast_audit():
    st.subheader("Suivi scientifique des prévisions")
    st.caption("Audit des prévisions historiques enregistrées par D03 et D05 ; aucune prévision future n'est utilisée comme observation réelle.")
    try:
        market, merged, _ = load_default_pipeline_outputs()
        if not {"split", "actual_next_ret"}.issubset(merged.columns):
            raise ValueError("Le pipeline ne contient pas les rendements réels t+1.")
        models = [col for col in merged.columns if col.startswith("pred_")]
        if not models:
            raise ValueError("Aucun modèle historique trouvé.")
        splits = [name for name in ("val", "test") if name in set(merged["split"])]
        if not splits:
            raise ValueError("Aucune période de validation ou de test trouvée.")
        choices = {"pred_arima": "ARIMA", "pred_sarimax": "SARIMAX", "pred_ml_random_forest": "Random Forest",
                   "pred_ml_hist_gb": "HistGradientBoosting", "pred_dl_lstm": "LSTM", "pred_dl_gru": "GRU"}
        c1, c2 = st.columns(2)
        model = c1.selectbox("Modèle", models, format_func=lambda x: choices.get(x, x),
                             index=models.index("pred_ml_random_forest") if "pred_ml_random_forest" in models else 0,
                             key="audit_model")
        split = c2.selectbox("Période", splits, index=len(splits) - 1,
                             format_func=lambda x: {"val": "Validation", "test": "Test"}[x], key="audit_split")
        audit = build_forecast_audit(merged, market, model, split)
        if audit.empty:
            st.warning("Aucune prévision exploitable pour cette sélection.")
            return
        error = audit["Erreur (points %)"]
        direction = (np.sign(audit["Rendement prévu (%)"]) == np.sign(audit["Rendement réel (%)"])).mean() * 100
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prévisions évaluées", f"{len(audit):,}")
        m2.metric("Exactitude directionnelle", f"{direction:.2f} %")
        m3.metric("MAE", f"{error.abs().mean():.3f} pts %")
        m4.metric("RMSE", f"{np.sqrt((error ** 2).mean()):.3f} pts %")
        st.caption("Les rendements log enregistrés ont été convertis en rendements simples. DA : proportion de signes identiques ; MAE/RMSE : erreurs sur les rendements en points de pourcentage simples.")
        view = st.radio("Visualisation", ["Rendements t+1", "Cours ajustés t+1"], horizontal=True, key="audit_view")
        columns = ["Rendement réel (%)", "Rendement prévu (%)"] if view == "Rendements t+1" else ["Cours ajusté réel ($)", "Cours ajusté prédit ($)"]
        chart = audit.dropna(subset=["Séance cible (t+1)"] + columns)
        if not chart.empty:
            fig = go.Figure()
            for col, color in zip(columns, ["#2DD4BF", "#60A5FA"]):
                fig.add_trace(go.Scatter(x=chart["Séance cible (t+1)"], y=chart[col], name=col,
                                         mode="lines", line=dict(color=color, width=1.6)))
            if view == "Rendements t+1":
                fig.add_hline(y=0, line_dash="dot", line_color="#64748B")
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0F172A", plot_bgcolor="#0F172A",
                              height=445, margin=dict(l=20, r=20, t=35, b=20),
                              hovermode="x unified", legend=dict(orientation="h", y=1.05),
                              xaxis_title="Séance cible t+1", yaxis_title="%" if view == "Rendements t+1" else "USD ajustés")
            st.plotly_chart(fig, use_container_width=True, key="forecast_audit_chart", config={"displaylogo": False, "scrollZoom": True})
        st.dataframe(audit.tail(30).iloc[::-1], use_container_width=True)
        st.download_button("Exporter les prévisions historiques (CSV)", audit.to_csv().encode("utf-8-sig"),
                           "audit_previsions_XLE.csv", "text/csv", key="download_forecast_audit")
    except Exception as exc:
        st.error(f"Audit indisponible : {type(exc).__name__}: {exc}")


def process_uploaded_csv(uploaded_file):
    """Permet à un utilisateur d'importer son propre fichier CSV (Date, Close, Open, High, Low, Volume)."""
    from src.models.ml_dl import run_ml_and_dl_suite
    raw = pd.read_csv(uploaded_file)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").set_index("Date")
    raw["XLE_Close"] = raw["Close"]
    raw["XLE_ret_log"] = np.log(raw["Close"] / raw["Close"].shift(1))
    n = len(raw)
    raw["split"] = ["train" if i < int(n * 0.6) else ("val" if i < int(n * 0.8) else "test") for i in range(n)]
    raw = raw.dropna(subset=["XLE_ret_log"])

    risk_df, _ = compute_garch_risk_metrics(raw, df_preds=None)
    feat_df, feat_cols = build_causal_features(raw, df_risk=risk_df)
    scaled_df, _ = scale_features_causal(feat_df, feat_cols)

    cfg = {
        "ml_dl": {
            "seed": 42,
            "lookback_window": 20,
            "batch_size": 32,
            "epochs": 15,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "early_stopping_patience": 4,
            "ml_models": {
                "random_forest": {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 10},
                "hist_gradient_boosting": {"max_iter": 100, "max_depth": 4, "learning_rate": 0.03, "l2_regularization": 1.0},
                "svr": {"C": 0.5, "epsilon": 0.005, "kernel": "rbf"},
            },
        }
    }
    preds_df, _ = run_ml_and_dl_suite(scaled_df, feat_cols, cfg)
    merged = preds_df.join(
        risk_df[["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]],
        how="inner",
    )
    return raw, merged


# ==============================================================================
# PORTEFEUILLE VIRTUEL LONG-ONLY — SQLite (migration JSON à la première utilisation)
# ==============================================================================
WALLET_PATH = Path(__file__).resolve().parent.parent / "data" / "portfolio_state.json"
DB_PATH = WALLET_PATH.with_name("portfolio.db")


@st.cache_resource
def get_portfolio_store():
    return PortfolioStore(DB_PATH)


WALLET_MODELS = {
    "Random Forest": "pred_ml_random_forest",
    "HistGradientBoosting": "pred_ml_hist_gb",
    "LSTM": "pred_dl_lstm",
    "GRU": "pred_dl_gru",
    "SARIMAX": "pred_sarimax",
}


def empty_wallet():
    return {
        "version": 1, "cash": 0.0, "shares": 0.0,
        "deposits": 0.0, "cost_basis": 0.0, "realized_pnl": 0.0,
        "history": [],
    }


def load_wallet():
    store = get_portfolio_store()
    existing = store.load("beginner")
    if existing is not None:
        return existing
    if not WALLET_PATH.exists():
        return store.get_or_create("beginner", empty_wallet())
    with WALLET_PATH.open(encoding="utf-8") as f:
        wallet = json.load(f)
    if not isinstance(wallet, dict) or wallet.get("version") != 1:
        raise ValueError("Format de portefeuille inconnu.")
    for key in ["cash", "shares", "deposits", "cost_basis", "realized_pnl"]:
        if not isinstance(wallet.get(key), (int, float)) or not math.isfinite(wallet[key]):
            raise ValueError(f"Valeur invalide : {key}")
        if key != "realized_pnl" and wallet[key] < 0:
            raise ValueError(f"Valeur négative : {key}")
    if not isinstance(wallet.get("history"), list):
        raise ValueError("Historique invalide.")
    return store.get_or_create("beginner", wallet)


def has_first_purchase(wallet):
    """Vrai uniquement si un achat a été enregistré dans l'historique."""
    return any(
        entry.get("Action") == "ACHAT"
        for entry in wallet.get("history", [])
    )


def apply_wallet_operation(wallet, action, amount=0.0, quantity=0.0, price=None,
                           fee_rate=0.0, model=None, session_date=None):
    """Calcule un nouvel état; aucun achat à crédit ni vente à découvert."""
    if action not in {"DEPOT", "ACHAT", "VENTE"}:
        raise ValueError("Opération inconnue.")
    result = {**wallet, "history": list(wallet["history"])}
    cash, shares = float(wallet["cash"]), float(wallet["shares"])
    fee = 0.0
    realized = 0.0
    if action == "DEPOT":
        amount = round(float(amount), 2)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Le dépôt doit être strictement positif.")
        result["cash"] = round(cash + amount, 2)
        result["deposits"] = round(wallet["deposits"] + amount, 2)
        quantity = 0.0
        price = None
    else:
        if price is None or not math.isfinite(price) or price <= 0:
            raise ValueError("Cours du marché indisponible.")
        if not math.isfinite(fee_rate) or not 0 <= fee_rate < 1:
            raise ValueError("Frais invalides.")
        if action == "ACHAT":
            amount = round(float(amount), 2)
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError("Le montant doit être strictement positif.")
            fee = round(amount * fee_rate, 2)
            if amount + fee > cash + 1e-9:
                raise ValueError("Cash insuffisant, frais compris.")
            quantity = amount / price
            result["cash"] = round(max(0.0, cash - amount - fee), 2)
            result["shares"] = shares + quantity
            result["cost_basis"] = wallet["cost_basis"] + amount + fee
        else:
            quantity = float(quantity)
            if not math.isfinite(quantity) or quantity <= 0 or quantity > shares + 1e-9 or shares <= 0:
                raise ValueError("Quantité supérieure aux parts détenues ou invalide.")
            quantity = min(quantity, shares)
            amount = round(quantity * price, 2)
            if amount <= 0:
                raise ValueError("Montant de la vente trop faible.")
            fee = round(amount * fee_rate, 2)
            removed_cost = wallet["cost_basis"] * quantity / shares
            realized = amount - fee - removed_cost
            result["cash"] = round(cash + amount - fee, 2)
            result["shares"] = max(0.0, shares - quantity)
            result["cost_basis"] = max(0.0, wallet["cost_basis"] - removed_cost)
            if result["shares"] < 1e-9:
                result["shares"], result["cost_basis"] = 0.0, 0.0
            result["realized_pnl"] = wallet["realized_pnl"] + realized
    result["history"].append({
        "Date": pd.Timestamp.now(tz="UTC").isoformat(),
        "Action": action,
        "Montant ($)": float(amount),
        "Quantité XLE": float(quantity),
        "Prix XLE ($)": float(price) if price is not None else None,
        "Frais ($)": float(fee),
        "Cash après ($)": float(result["cash"]),
        "Parts après": float(result["shares"]),
        "Dépôts cumulés ($)": float(result["deposits"]),
        "P&L réalisé ($)": float(realized),
        "Stratégie": model,
        "Séance du cours": str(session_date.date()) if session_date is not None else None,
    })
    return result


def client_signal(pred_return, threshold, shares, cash):
    """Signal Long-Only : impossible de vendre sans avoir préalablement acheté."""
    if pred_return > threshold:
        return "ACHETER" if cash > 0 else "RESTER EN CASH / CONSERVER"
    if pred_return < -threshold and shares > 0:
        return "VENDRE"
    return "CONSERVER" if shares > 0 else "RESTER EN CASH"


def commit_wallet_operation(wallet, *, snapshot_price=None, snapshot_date=None, decision_id=None, **kwargs):
    try:
        updated = apply_wallet_operation(wallet, **kwargs)
        saved = get_portfolio_store().commit(
            "beginner", wallet["revision"], updated, [updated["history"][-1]],
            price=kwargs.get("price", snapshot_price), date=kwargs.get("session_date", snapshot_date),
            decision_id=decision_id,
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.error(f"Opération non enregistrée : {exc}")
        return False
    st.session_state["wallet"] = saved
    return True


def monitor_portfolio(mode, wallet, price, date, signal, var_rate, regime):
    """Valorise la position au cours disponible et évalue les alertes persistantes."""
    store = get_portfolio_store()
    try:
        if price is not None and date is not None:
            store.record_market(mode, price, date)
        position = calculate_position_pnl(wallet["shares"], wallet["cost_basis"], price)
        value = position["market_value"]
        total = wallet["cash"] + value if value is not None else None
        rate = safe_number(var_rate)
        risk_pct = (100 * rate * value / total
                    if rate is not None and rate >= 0 and value is not None and total is not None and total > 0
                    else (0.0 if rate is not None and wallet["shares"] == 0 else None))
        pnl_pct = position["return_pct"] if wallet["shares"] > 0 else 0.0
        for message in store.evaluate_alerts(mode, signal=signal, pnl_pct=pnl_pct,
                                             risk_pct=risk_pct, regime=regime):
            st.warning("🔔 " + message)
        unread = store.unread_count(mode)
        if unread:
            st.sidebar.warning(f"🔔 {unread} alerte(s) non lue(s) — consultez la page Alertes.")
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.warning(f"Suivi SQLite temporairement indisponible : {exc}")


def simulate_alerts_in_test_db(mode, settings, previous_signal, current_signal,
                               pnl_pct, risk_pct, regime):
    """Vérifie le véritable moteur d'alertes sans écrire dans portfolio.db."""
    with TemporaryDirectory(prefix="xle_alerts_test_") as tmp:
        sandbox = PortfolioStore(Path(tmp) / "test_alerts.db")
        sandbox.get_or_create(mode, empty_portfolio())
        sandbox.set_alert_settings(mode, settings)
        # Initialiser l'état de départ dans la zone neutre.
        sandbox.evaluate_alerts(mode, signal=previous_signal, pnl_pct=0.0,
                                risk_pct=0.0, regime="Calme")
        messages = sandbox.evaluate_alerts(
            mode, signal=current_signal, pnl_pct=pnl_pct,
            risk_pct=risk_pct, regime=regime,
        )
        repeated = sandbox.evaluate_alerts(
            mode, signal=current_signal, pnl_pct=pnl_pct,
            risk_pct=risk_pct, regime=regime,
        )
        return messages, repeated


def render_alert_test(mode, settings):
    with st.expander("🧪 Tester mes alertes (données fictives)"):
        st.caption(
            "Ce test utilise vos réglages enregistrés mais une base SQLite temporaire. "
            "Il ne modifie ni votre portefeuille, ni votre historique d'alertes."
        )
        if not any(settings[key] for key in (
            "gain_enabled", "loss_enabled", "signal_enabled",
            "risk_enabled", "turbulent_enabled",
        )):
            st.info("Aucune alerte n'est activée. Activez et enregistrez d'abord les alertes souhaitées.")
        with st.form(f"alert_sandbox_{mode}"):
            signals = ["RESTER EN CASH", "ACHETER", "VENDRE", "CONSERVER"]
            previous = st.selectbox("Signal précédent", signals, index=0)
            current = st.selectbox("Nouveau signal", signals, index=1)
            pnl = st.number_input("Performance latente simulée (%)", value=6.0, step=0.5)
            risk = st.number_input("VaR portefeuille simulée (%)",
                                   min_value=0.0, value=3.0, step=0.5)
            regime = st.radio("Régime simulé", ["Calme", "Turbulent"], index=1)
            submitted = st.form_submit_button("Exécuter le test")
        if submitted:
            try:
                messages, repeated = simulate_alerts_in_test_db(
                    mode, settings, previous, current, pnl, risk, regime,
                )
                if messages:
                    st.success(f"{len(messages)} notification(s) de test déclenchée(s).")
                    for message in messages:
                        st.warning("TEST — " + message)
                else:
                    st.info("Aucune condition d'alerte activée n'est atteinte.")
                if not repeated:
                    st.success("Anti-répétition : aucune nouvelle notification au deuxième contrôle identique.")
                else:
                    st.error("Anti-répétition : anomalie détectée dans le moteur.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                st.error(f"Test indisponible : {exc}")


def render_alert_preferences(mode):
    store = get_portfolio_store()
    st.markdown("#### Alertes personnalisées")
    st.caption("Alertes locales persistantes, vérifiées pendant la consultation et l'actualisation du mode actif. Aucun ordre automatique.")
    saved = store.get_alert_settings(mode)
    with st.form(f"alert_preferences_{mode}"):
        signal = st.checkbox("Changement de signal", value=saved["signal_enabled"])
        gain = st.checkbox("Gain latent atteint", value=saved["gain_enabled"])
        gain_pct = st.number_input("Seuil de gain (%)", min_value=0.01, value=float(saved["gain_pct"]), step=0.5)
        loss = st.checkbox("Perte latente atteinte", value=saved["loss_enabled"])
        loss_pct = st.number_input("Seuil de perte (%)", min_value=0.01, value=float(saved["loss_pct"]), step=0.5)
        risk = st.checkbox("VaR du portefeuille dépassée", value=saved["risk_enabled"])
        risk_pct = st.number_input("Seuil VaR 95 % (%)", min_value=0.01, value=float(saved["risk_pct"]), step=0.5)
        turbulent = st.checkbox("Passage en régime turbulent GARCH", value=saved["turbulent_enabled"])
        if st.form_submit_button("Enregistrer les alertes", type="primary"):
            try:
                store.set_alert_settings(mode, dict(signal_enabled=signal, gain_enabled=gain, gain_pct=gain_pct,
                    loss_enabled=loss, loss_pct=loss_pct, risk_enabled=risk, risk_pct=risk_pct,
                    turbulent_enabled=turbulent))
                st.rerun()
            except (ValueError, sqlite3.Error, OSError) as exc:
                st.error(str(exc))
    st.caption("Gain/perte : % du prix de revient des parts encore détenues. VaR : % de la valeur totale, pondérée par l'exposition XLE. Les seuils sont des paramètres de simulation.")
    st.markdown("#### Centre de notifications")
    alerts = store.alerts(mode)
    if alerts:
        if st.button("Marquer toutes comme lues", key=f"read_alerts_{mode}"):
            store.mark_alerts_read(mode)
            st.rerun()
        st.dataframe(pd.DataFrame([{
            "Date UTC": a["created_at"][:19].replace("T", " "),
            "Alerte": a["message"], "État": "Lue" if a["is_read"] else "Nouvelle",
        } for a in alerts]), hide_index=True, use_container_width=True)
        st.caption("100 dernières alertes affichées; journal conservé dans SQLite.")
    else:
        st.info("Aucune alerte enregistrée.")

    render_alert_test(mode, saved)


def render_portfolio_history_and_report(mode, wallet, price, date):
    st.markdown("#### Évolution de mon portefeuille")
    snapshots = get_portfolio_store().snapshots(mode)
    if snapshots:
        frame = pd.DataFrame(snapshots)
        times = pd.to_datetime(frame["recorded_at"], utc=True, format="mixed")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=times, y=frame["total_value"], mode="lines+markers",
                                 name="Valeur totale", line=dict(color="#0d7490", width=3)))
        fig.add_trace(go.Scatter(x=times, y=frame["deposits"], mode="lines",
                                 name="Capital versé", line=dict(color="#94a3b8", dash="dash", shape="hv")))
        fig.add_trace(go.Scatter(x=times, y=frame["total_pnl"], mode="lines+markers",
                                 name="Gain/perte net", visible="legendonly", line=dict(color="#16a34a")))
        fig.update_layout(height=350, xaxis_title="Date d'enregistrement (UTC)", yaxis_title="USD",
                          hovermode="x unified", margin=dict(t=20,b=15,l=10,r=15),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True, key=f"portfolio_evolution_{mode}")
        st.caption("Historique réellement enregistré depuis cette mise à jour. Le capital versé est séparé des gains; les périodes sans cours disponible ne sont pas valorisées.")
    else:
        st.info("Pas encore de valorisation enregistrée.")
    st.markdown("#### Rapport PDF du portefeuille")
    st.caption("Situation du portefeuille, performance, courbe historique et journal des transactions.")
    signature = (wallet["revision"], snapshots[-1]["id"] if snapshots else None, price, str(date))
    report_key = f"portfolio_pdf_{mode}"
    if st.button("Préparer mon rapport PDF", key=f"prepare_pdf_{mode}"):
        try:
            with st.spinner("Génération du rapport..."):
                content = create_portfolio_pdf(mode, wallet, snapshots, price, date)
                st.session_state[report_key] = (signature, content)
        except Exception as exc:
            st.error(f"Rapport non généré : {exc}")
    cached = st.session_state.get(report_key)
    if cached and cached[0] == signature:
        st.download_button("Télécharger le rapport PDF", data=cached[1], mime="application/pdf",
                           file_name=f"rapport_XLE_{mode}.pdf", key=f"download_pdf_{mode}")


def restore_preferences(mode, keys):
    flag = f"_preferences_loaded_{mode}"
    if not st.session_state.get(flag):
        prefs = get_portfolio_store().get_preferences(mode)
        for key in keys:
            if key in prefs:
                st.session_state[key] = prefs[key]
        st.session_state[flag] = True


def persist_preferences(mode, keys):
    current = {key: st.session_state[key] for key in keys}
    store = get_portfolio_store()
    if current != store.get_preferences(mode):
        store.set_preferences(mode, current)


BEGINNER_PREFS = ("beginner_model_col", "beginner_tx_bps", "beginner_var_budget_pct",
                  "beginner_risk_mult", "beginner_capital", "beginner_allow_short")
ADVANCED_PREFS = ("model_col", "tx_bps", "allow_short", "risk_mult", "capital")



# ==============================================================================
# EXPLICABILITÉ DE LA RÈGLE DE TRADING ET JOURNAL PERSISTANT
# ==============================================================================
def decision_context(model, forecast_date, market_date, prediction, threshold, regime,
                     var_rate, garch_limit, signal, status, operation, exposure_pct,
                     suggested_usd, reason):
    def pct(value):
        value = safe_number(value)
        return value * 100 if value is not None else None

    return dict(model=model, forecast_date=pd.Timestamp(forecast_date).strftime("%Y-%m-%d"),
                market_date=pd.Timestamp(market_date).strftime("%Y-%m-%d") if market_date is not None else None,
                prediction_pct=pct(prediction), threshold_pct=pct(threshold),
                regime=str(regime), var_pct=pct(var_rate), garch_limit_pct=pct(garch_limit),
                signal=signal, status=status, operation=operation,
                exposure_pct=safe_number(exposure_pct), suggested_usd=safe_number(suggested_usd),
                reason=reason)


def beginner_decision_reason(prediction, threshold, shares, cash, max_buy, valid, suggested_buy):
    """Explique exactement la règle Long-Only utilisée par client_signal."""
    if not valid:
        return "NON_EXECUTABLE", None, "Cours ou prévision de marché indisponible : aucune opération."
    if prediction > threshold:
        if cash <= 0:
            return "AUCUNE_OPERATION", None, "Le rendement prévu dépasse le seuil positif, mais aucun cash n'est disponible."
        if max_buy <= 0:
            return "AUCUNE_OPERATION", None, "Signal positif, mais le cash ne permet pas un achat au centime, frais compris."
        return "EN_ATTENTE", "ACHAT", (
            "Le rendement logarithmique prévu dépasse le seuil positif. "
            "Le montant indicatif tient compte de la VaR, du plafond GARCH, des parts déjà détenues et du cash disponible."
            + (" Le montant indicatif est nul : un achat personnalisé reste possible dans la limite du cash."
               if suggested_buy <= 0 else "")
        )
    if prediction < -threshold:
        if shares > 0:
            return "EN_ATTENTE", "VENTE", "Le rendement prévu est inférieur au seuil négatif. Des parts XLE sont détenues ; leur quantité à vendre est choisie par le client."
        return "AUCUNE_OPERATION", None, "Le rendement prévu est inférieur au seuil négatif, mais aucune part XLE n'est détenue. Pas de vente à découvert."
    return "AUCUNE_OPERATION", None, "Le rendement prévu se situe entre les deux seuils (bornes incluses). " + (
        "Les parts existantes sont conservées." if shares > 0 else "Le portefeuille reste en cash."
    )


def advanced_decision_reason(prediction, threshold, allow_short, rebalance):
    """Le signal donne une allocation cible ; une réallocation peut être une vente."""
    if prediction > threshold:
        reason = "Le rendement logarithmique prévu dépasse le seuil positif. L'allocation cible est plafonnée par GARCH."
    elif prediction < -threshold and allow_short:
        reason = "Le rendement prévu est inférieur au seuil négatif. Le signal Short est réservé au backtest."
    elif prediction < -threshold:
        reason = "Le rendement prévu est inférieur au seuil négatif. En Long-Only, l'allocation cible est de 0 %."
    else:
        reason = "Le rendement prévu se situe entre les deux seuils (bornes incluses). L'allocation cible est de 0 %."
    if rebalance is None:
        return "NON_EXECUTABLE", None, reason + " Aucune réallocation exécutable dans ce contexte."
    op = rebalance["action"]
    if op == "ACHAT":
        return "EN_ATTENTE", op, reason + " La position actuelle est inférieure à la cible : un achat est proposé, cash et frais pris en compte."
    if op == "VENTE":
        return "EN_ATTENTE", op, reason + " La position actuelle dépasse la cible : une vente de réduction est proposée."
    return "AUCUNE_OPERATION", None, reason + " La position est déjà à la cible réalisable : aucune opération."


def model_label(code):
    return next((name for name, col in WALLET_MODELS.items() if col == code), code)


def record_current_decision(mode, wallet, context, live):
    if not live:
        return None
    try:
        return get_portfolio_store().record_decision(mode, wallet["revision"], context)
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.error(f"Journal indisponible : {exc}. Confirmation de l'ordre désactivée.")
        return None


def render_decision_explanation(mode, context, decision_id):
    def percent(key, signed=False):
        value = context.get(key)
        return f"{value:+.3f} %" if value is not None and signed else (
            f"{value:.3f} %" if value is not None else "Indisponible")
    st.markdown("#### Pourquoi cette décision ?")
    rows = [
        ("Modèle sélectionné", model_label(context["model"])),
        ("Rendement logarithmique prévu t+1", percent("prediction_pct", True)),
        ("Seuil de décision (±)", percent("threshold_pct")),
        ("Régime GARCH", context["regime"]),
        ("VaR 95 % estimée de XLE", percent("var_pct")),
        ("Plafond GARCH", percent("garch_limit_pct")),
        ("Plafond indicatif VaR + GARCH" if mode == "beginner" else "Allocation cible", percent("exposure_pct")),
        ("Opération proposée", context["operation"] or "Aucune"),
        ("Montant indicatif (hors frais)", show_money(context["suggested_usd"]) if context["suggested_usd"] is not None else "—"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Indicateur", "Valeur"]),
                 hide_index=True, use_container_width=True)
    st.write(context["reason"])
    if decision_id is not None:
        st.caption(f"Signal enregistré dans le journal · référence nº {decision_id}")
    else:
        st.caption("Ce contexte n'est pas enregistré comme signal de marché exécutable.")
    st.caption("Explication de la règle de décision, pas de la contribution individuelle des variables du modèle. Prévisions incertaines ; aucune opération réelle.")


def render_decision_refusal(mode, wallet, decision_id, context):
    if decision_id is not None and context["operation"] is not None:
        if st.button("Ne pas suivre ce signal", key=f"refuse_{mode}_{decision_id}",
                     use_container_width=True):
            try:
                added = get_portfolio_store().refuse_decision(mode, decision_id, wallet["revision"])
                st.success("Refus enregistré. Le portefeuille reste inchangé." if added
                           else "Ce refus est déjà enregistré.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                st.error(f"Refus non enregistré : {exc}")
        st.caption("Un refus peut être suivi d'une confirmation ultérieure. Les deux réponses sont conservées.")


def decision_status(record):
    return {"ACHAT": "Achat confirmé", "VENTE": "Vente confirmée", "REFUS": "Signal refusé"}.get(
        record["last_response"], {"EN_ATTENTE": "Sans réponse", "AUCUNE_OPERATION": "Aucune opération",
                                   "NON_EXECUTABLE": "Non exécutable"}[record["status"]])


def render_decision_journal(mode):
    st.subheader("Journal des décisions")
    st.caption("Signaux de marché consultés dans la recommandation du jour · mode "
               + ("Débutant" if mode == "beginner" else "Avancé") + " · dates d'enregistrement en UTC.")
    st.info("Sans réponse signifie qu'aucun choix explicite n'a été enregistré. Un refus nécessite un clic ; les signaux sans opération sont distingués.")
    try:
        store = get_portfolio_store()
        records = store.decisions(mode)
        responses = store.decision_responses(mode)
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.error(f"Journal indisponible : {exc}")
        return
    if not records:
        st.write("Aucune décision enregistrée dans ce mode. Consultez la recommandation du jour avec les données de marché actualisées.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Signaux (affichés)", len(records))
    c2.metric("Confirmations", sum(r["last_response"] in ("ACHAT", "VENTE") for r in records))
    c3.metric("Refus (dernière réponse)", sum(r["last_response"] == "REFUS" for r in records))
    status = st.selectbox("Filtrer les décisions", ["Toutes", "Achat confirmé", "Vente confirmée",
                          "Signal refusé", "Sans réponse", "Aucune opération", "Non exécutable"],
                          key=f"decision_filter_{mode}")
    filtered = [r for r in records if status == "Toutes" or decision_status(r) == status]
    if filtered:
        table = pd.DataFrame([{
            "N°": r["id"], "Consulté (UTC)": r["created_at"], "Séance de prévision": r["forecast_date"],
            "Séance du cours": r["market_date"], "Modèle": model_label(r["model"]),
            "Signal": r["signal"], "Opération proposée": r["operation"] or "—",
            "Rendement prévu (%)": r["prediction_pct"], "Seuil (± %)": r["threshold_pct"],
            "Régime GARCH": r["regime"], "VaR (%)": r["var_pct"], "Exposition (%)": r["exposure_pct"],
            "Montant indicatif ($)": r["suggested_usd"], "Décision du client": decision_status(r),
            "Montant exécuté ($)": r["executed_amount"], "Quantité exécutée": r["executed_quantity"],
            "Transaction liée": r["transaction_id"], "Nombre de réponses": r["response_count"],
            "Explication": r["reason"],
        } for r in filtered])
        display_table = table[[
            "N°", "Consulté (UTC)", "Signal", "Opération proposée",
            "Décision du client", "Montant exécuté ($)",
        ]]

        st.caption("Sélectionnez une ligne pour consulter l’explication de la décision.")
        selection_key = f"decision_table_{mode}_{status}_{hash(tuple(r['id'] for r in filtered))}"
        event = st.dataframe(
            display_table,
            hide_index=True,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            key=selection_key,
        )
        if event.selection.rows:
            row_index = event.selection.rows[0]
            if 0 <= row_index < len(filtered):
                selected = filtered[row_index]
                st.divider()
                render_decision_explanation(mode, selected, selected["id"])

        st.download_button("Exporter les décisions (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                           f"decisions_{mode}.csv", "text/csv", key=f"export_decisions_{mode}")
    else:
        st.info("Aucun résultat pour ce filtre.")
    st.markdown("#### Historique des réponses explicites")
    if responses:
        history = pd.DataFrame([{
            "Signal nº": r["decision_id"], "Réponse (UTC)": r["created_at"], "Signal": r["signal"],
            "Réponse": {"REFUS": "Signal refusé", "ACHAT": "Achat confirmé", "VENTE": "Vente confirmée"}[r["response"]],
            "Transaction liée": r["transaction_id"], "Montant ($)": r["amount"], "Quantité XLE": r["quantity"],
        } for r in responses])
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.download_button("Exporter les réponses (CSV)", history.to_csv(index=False).encode("utf-8-sig"),
                           f"reponses_{mode}.csv", "text/csv", key=f"export_responses_{mode}")
    else:
        st.caption("Aucune confirmation ou refus explicite pour le moment.")
    st.caption("Affichage et export : 1 000 derniers signaux et 1 000 dernières réponses par mode. Les entrées plus anciennes restent en base.")


# ==============================================================================
# EN-TÊTE ET NAVIGATION LATÉRALE
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h2 style="margin:0;">XLE Trading Assistant : Investir sans Stress</h2>
        <p style="margin:0.3rem 0 0 0; opacity:0.85;">
            Assistant intelligent d'aide à la décision — Prévisions IA & Protection anti-krach GARCH
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Navigation")
    user_mode = st.radio(
        "Mode d'utilisation", ["Débutant", "Avancé"], key="user_mode",
    )
    if user_mode == "Débutant":
        st.caption("Budget virtuel libre · Long-Only · portefeuille local")
    else:
        st.caption("Version initiale · portefeuille de simulation · réglages avancés")
    st.divider()
    pages = [
        "1. Recommandation du Jour",
        "2. Mon Portefeuille & Performance",
        "3. Simulateur de Stratégie",
        "4. Alertes & Explorateur de Risque",
        "5. Marché XLE — Trading Dashboard",
        "6. Suivi des prévisions IA",
        "7. Journal des décisions",
    ]
    # Déblocage persistant du simulateur après un achat confirmé.
    # L'accès ne dépend ni du signal actuel ni du nombre de parts encore détenues.
    if user_mode == "Débutant":
        try:
            navigation_wallet = load_wallet()
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            st.error(f"Impossible de lire le portefeuille SQLite : {exc}")
            st.stop()
        if not has_first_purchase(navigation_wallet):
            pages.remove("3. Simulateur de Stratégie")
            st.caption("🔒 Le simulateur de stratégie sera disponible après votre premier achat confirmé.")
    navigation_key = "navigation_beginner" if user_mode == "Débutant" else "navigation_advanced"
    if st.session_state.get(navigation_key) not in pages:
        st.session_state[navigation_key] = pages[0]
    page = st.radio("Choisissez un écran :", pages, key=navigation_key)

    st.divider()
    st.subheader("Source de données")
    live_mode = st.toggle("Mise à jour du marché (Yahoo Finance)", value=True)
    uploaded = st.file_uploader("Importer un CSV personnalisé (optionnel)", type=["csv"])

if page == "7. Journal des décisions":
    render_decision_journal("beginner" if user_mode == "Débutant" else "advanced")
    st.stop()

# Le tableau de bord du marché se charge sans réentraîner les modèles.
if page == "5. Marché XLE — Trading Dashboard":
    if not live_mode:
        st.info("Activez la mise à jour du marché dans la barre latérale pour consulter XLE.")
    else:
        if hasattr(st, "fragment"):
            st.caption("Actualisation automatique toutes les 5 minutes tant que cette page reste ouverte.")
            st.fragment(run_every=300)(render_xle_market_dashboard)()
        else:
            st.caption("Utilisez « Actualiser » pour rafraîchir le marché. Streamlit récent active l'actualisation automatique.")
            render_xle_market_dashboard()
    st.stop()

# L'audit est indépendant des cotations et du portefeuille.
if page == "6. Suivi des prévisions IA":
    render_forecast_audit()
    st.stop()

# ==============================================================================
# MODES D'UTILISATION : deux versions indépendantes dans la même application.
# ==============================================================================
def compute_beginner_simulation(merged, model_col, capital, tx_bps, var_budget_fraction):
    """Simule Validation et Test indépendamment, avec GARCH + limite VaR."""
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Le capital simulé doit être strictement positif.")
    if not 0 <= var_budget_fraction <= 1 or not 0 <= tx_bps <= 50:
        raise ValueError("Paramètres de simulation invalides.")
    required = {"split", "actual_next_ret", model_col, "var_95_pct", "max_allowed_weight"}
    if not required.issubset(merged.columns):
        raise ValueError("Données historiques ou prévision du modèle indisponibles.")
    history = merged.copy().sort_index()
    for col in ("actual_next_ret", model_col, "var_95_pct", "max_allowed_weight"):
        history[col] = pd.to_numeric(history[col], errors="coerce")
    # Absence de prévision valide : ne rien simuler plutôt que supposer un rendement.
    # Ne pas supprimer des journées internes car cela fausserait le capital.
    results = {}
    for split in ("val", "test"):
        subset = history.loc[history["split"] == split].copy()
        if subset.empty:
            continue
        if not np.isfinite(subset[["actual_next_ret", model_col]].to_numpy()).all():
            raise ValueError(f"Des rendements ou prévisions manquent dans la période {split}.")
        rates = subset["var_95_pct"]
        valid_rates = rates.where(np.isfinite(rates) & (rates > 0))
        var_weight = (var_budget_fraction / valid_rates).clip(0.0, 1.0).fillna(0.0)
        garch_weight = subset["max_allowed_weight"].where(
            np.isfinite(subset["max_allowed_weight"]), 0.0
        ).clip(0.0, 1.0)
        subset["max_allowed_weight"] = np.minimum(garch_weight, var_weight)
        # Chaque période démarre en cash, avec son propre capital et ses frais.
        backtest = run_strategy_backtest(
            df_merged=subset, pred_col=model_col, initial_capital=capital,
            transaction_cost_bps=tx_bps, allow_short=False, use_garch_sizing=True,
        )
        results[split] = (backtest, compute_strategy_metrics(backtest, capital))
    return results


def render_beginner_strategy_simulator(wallet):
    """Page autonome disponible après le premier achat sauvegardé dans SQLite."""
    st.subheader("3. Simulateur de Stratégie — Débutant")
    if not has_first_purchase(wallet):
        st.warning("Le simulateur est verrouillé jusqu'à votre premier achat confirmé.")
        return
    st.success("Simulateur débloqué : votre premier achat XLE a été enregistré.")
    st.caption(
        "Simulation historique automatique Long-Only. Elle repose sur les prévisions "
        "D03/D05 enregistrées et n'exécute aucune transaction dans votre portefeuille."
    )
    try:
        _, merged, _ = load_default_pipeline_outputs()
    except Exception as exc:
        st.error(f"Historique du projet indisponible : {exc}")
        return
    st.caption("Source fixe : données historiques du projet. Le cours en direct et le CSV importé n'altèrent pas ce backtest.")
    models = {name: col for name, col in WALLET_MODELS.items() if col in merged.columns}
    if not models:
        st.error("Aucun modèle historique disponible.")
        return
    names = list(models)
    selected = st.session_state.get("beginner_model_col")
    idx = next((i for i, n in enumerate(names) if models[n] == selected), 0)
    # Ces widgets ne changent pas le modèle, le budget VaR ni les frais du portefeuille.
    with st.form("beginner_strategy_sim_form"):
        c1, c2 = st.columns(2)
        with c1:
            model_name = st.selectbox("Modèle à simuler", names, index=idx)
            capital = st.number_input("Capital virtuel du backtest ($)", min_value=0.01,
                                      value=max(0.01, float(wallet["deposits"])),
                                      step=100.0, format="%.2f")
        with c2:
            var_budget = st.number_input(
                "Budget VaR 95 % simulé (%)", min_value=0.0, max_value=100.0,
                value=float(st.session_state["beginner_var_budget_pct"]), step=0.1,
            )
            tx_bps = st.number_input(
                "Frais simulés (points de base)", min_value=0.0, max_value=50.0,
                value=min(50.0, max(0.0, float(st.session_state["beginner_tx_bps"]))), step=1.0,
            )
        submitted = st.form_submit_button("Lancer la simulation", type="primary")
    if submitted:
        st.session_state["beginner_simulation_params"] = (
            model_name, float(capital), float(tx_bps), float(var_budget),
        )
    params = st.session_state.get("beginner_simulation_params")
    if params is None:
        st.info("Choisissez les paramètres puis lancez votre simulation.")
        return
    model_name, capital, tx_bps, var_budget = params
    if model_name not in models:
        st.warning("Le modèle sélectionné n'est plus disponible. Relancez une simulation.")
        return
    try:
        results = compute_beginner_simulation(
            merged, models[model_name], capital, tx_bps, var_budget / 100.0,
        )
    except Exception as exc:
        st.error(f"Simulation historique indisponible : {exc}")
        return
    st.markdown(f"#### Résultats : {model_name}")
    st.caption(f"Capital par période : {capital:,.2f} $ · Budget VaR : {var_budget:.2f} % · Frais : {tx_bps:.1f} bps")
    if not results:
        st.warning("Aucune période de validation ou de test disponible.")
        return
    for split, title in (("val", "Validation (2023–2024)"),
                         ("test", "Test (2025–30/10/2026)")):
        if split not in results:
            continue
        bt, metrics = results[split]
        st.markdown("##### " + title)
        cols = st.columns(4)
        cols[0].metric("Capital final net", f"{metrics['Capital_Final_Net_USD']:,.2f} $",
                       f"{metrics['Rendement_Total_Net_Pct']:+.2f} %")
        cols[1].metric("Baisse maximale", f"{metrics['Max_Drawdown_Net_Pct']:.2f} %",
                       f"XLE : {metrics['Max_Drawdown_BuyHold_Pct']:.2f} %", delta_color="off")
        cols[2].metric("Ratio de Sharpe", f"{metrics['Sharpe_Ratio_Net']:.2f}")
        cols[3].metric("Jours actifs gagnants", f"{metrics['Win_Rate_Jours_Actifs_Pct']:.1f} %")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt.index, y=bt["equity_net"], mode="lines",
                                 name="Stratégie nette", line=dict(color="#0D7490", width=3)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt["equity_buy_hold"], mode="lines",
                                 name="Buy & Hold XLE", line=dict(color="#94A3B8", dash="dash")))
        fig.add_hline(y=capital, line_dash="dot", line_color="#64748B")
        fig.update_layout(height=320, hovermode="x unified", yaxis_title="Capital (USD)",
                          xaxis_title="Séance historique", margin=dict(t=15, b=10, l=15, r=15),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True, key=f"beginner_sim_{split}")
    st.caption(
        "Les périodes Validation et Test repartent chacune en cash avec le même capital. "
        "Les frais simulés portent sur la variation d'exposition. La courbe ne reproduit pas "
        "vos opérations manuelles ; les performances passées ne garantissent pas les performances futures."
    )


def render_beginner_mode(page, live_mode, uploaded):
    # Capital scientifique du backtest distinct de l'argent virtuel du client.
    if "beginner_capital" not in st.session_state:
        st.session_state["beginner_capital"] = 100000.0
    try:
        st.session_state["wallet"] = load_wallet()
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        st.error(f"Impossible de lire le portefeuille SQLite : {exc}")
        st.stop()
    wallet = st.session_state["wallet"]
    if "beginner_model_col" not in st.session_state:
        st.session_state["beginner_model_col"] = "pred_ml_random_forest"
    if "beginner_tx_bps" not in st.session_state:
        st.session_state["beginner_tx_bps"] = 10.0
    if "beginner_allow_short" not in st.session_state:
        st.session_state["beginner_allow_short"] = False  # backtest uniquement
    if "beginner_risk_mult" not in st.session_state:
        st.session_state["beginner_risk_mult"] = 1.0
    if "beginner_var_budget_pct" not in st.session_state:
        # Hypothèse de simulation modifiable (pas une recommandation financière).
        st.session_state["beginner_var_budget_pct"] = 2.0

    restore_preferences("beginner", BEGINNER_PREFS)
    if page == "3. Simulateur de Stratégie":
        render_beginner_strategy_simulator(wallet)
        return

    if page == "1. Recommandation du Jour":
        with st.sidebar:
            st.divider()
            st.subheader("Stratégie du portefeuille virtuel")
            names = list(WALLET_MODELS)
            initial = next((i for i, n in enumerate(names)
                            if WALLET_MODELS[n] == st.session_state["beginner_model_col"]), 0)
            selected_model = st.selectbox("Modèle", names, index=initial, key=f"beginner_wallet_model_{initial}")
            st.session_state["beginner_model_col"] = WALLET_MODELS[selected_model]
            st.session_state["beginner_var_budget_pct"] = st.number_input(
                "Budget VaR 95 % simulé (% du portefeuille)",
                min_value=0.0, max_value=100.0, value=float(st.session_state["beginner_var_budget_pct"]),
                step=0.1, help="Hypothèse modifiable pour estimer un montant indicatif, sans garantie.",
            )

    persist_preferences("beginner", BEGINNER_PREFS)

    # Actualisation manuelle des deux sources (cours et prévisions).
    if st.sidebar.button("Actualiser les données et la prévision"):
        load_xle_market_prices.clear()
        load_live_updated_pipeline.clear()
        st.rerun()

    market_price = None
    market_date = None
    market_prices = None
    market_checked_at = None
    if live_mode and uploaded is None:
        try:
            market_prices, market_checked_at = load_xle_market_prices()
            market_price = float(market_prices.iloc[-1])
            market_date = market_prices.index[-1]
            st.sidebar.metric("Dernier cours XLE disponible", f"{market_price:.2f} USD")
            st.sidebar.caption(f"Séance : {market_date:%d/%m/%Y} — Yahoo Finance")
            st.sidebar.caption(f"Consultation : {market_checked_at:%d/%m/%Y %H:%M} (New York)")
            st.sidebar.caption("Cours potentiellement différé; la séance du jour peut être en cours.")
        except Exception as exc:
            st.sidebar.warning("Cours XLE du marché indisponible.")
            st.sidebar.caption(f"{type(exc).__name__}: {exc}")
    else:
        st.sidebar.caption("Cours du marché désactivé en mode audit/CSV.")

    forecast_source = "Historique gelé"
    live_failed = False
    latest_row = None
    if uploaded is not None:
        df_data, merged = process_uploaded_csv(uploaded)
        feat_imp = {}
        if st.session_state["beginner_model_col"] not in merged.columns:
            st.session_state["beginner_model_col"] = "pred_ml_random_forest"
        forecast_source = "Historique CSV"
        st.sidebar.success("Dataset CSV chargé")
    else:
        df_data, merged, feat_imp = load_default_pipeline_outputs()
        if live_mode:
            try:
                df_data, latest_row, live_importance = load_live_updated_pipeline(
                    st.session_state["beginner_model_col"]
                )
                feat_imp = live_importance
                forecast_source = "Prévision recalculée"
                st.sidebar.success(f"Dernière séance disponible : {latest_row.name:%Y-%m-%d}")
            except Exception as exc:
                live_failed = True
                st.sidebar.warning("Prévision en direct indisponible. Affichage historique uniquement.")
                st.sidebar.caption(f"Cause : {type(exc).__name__}: {exc}")
        else:
            st.sidebar.caption("Mode Audit Historique (Gelé D02)")

    working_merged = merged.copy()
    working_merged["max_allowed_weight"] = (working_merged["max_allowed_weight"] * st.session_state["beginner_risk_mult"]).clip(0.0, 1.0)

    if latest_row is not None:
        last_row = latest_row.copy()
        last_row["max_allowed_weight"] = float(np.clip(
            last_row["max_allowed_weight"] * st.session_state["beginner_risk_mult"], 0.0, 1.0
        ))
    else:
        last_row = working_merged.iloc[-1]
    forecast_date = last_row.name
    # La prévision est calculée sur des données ajustées. Pour son prix cible,
    # employer si possible le cours non ajusté de la séance de référence t.
    last_close = float(df_data.loc[forecast_date, "XLE_Close"])
    reference_close = None
    if latest_row is not None and market_prices is not None:
        reference_close = market_prices.get(pd.Timestamp(forecast_date).normalize())
        if reference_close is not None:
            reference_close = float(reference_close)
    forecast_reference_price = reference_close if reference_close is not None else last_close

    st.sidebar.caption(f"Date de la prévision : {forecast_date:%Y-%m-%d}")
    st.sidebar.caption(f"Source : {forecast_source}")

    # Valorisation du portefeuille exclusivement avec le cours de marché.
    # Si aucune cotation n'est disponible, on ne substitue pas un vieux cours.
    shares = float(wallet["shares"])
    current_position_value = (
        shares * market_price if market_price is not None
        else (0.0 if shares == 0 else float("nan"))
    )
    total_portfolio_value = float(wallet["cash"]) + current_position_value
    can_trade = (
        live_mode and uploaded is None and not live_failed
        and latest_row is not None and market_price is not None
        and market_date >= pd.Timestamp(forecast_date).normalize()
    )

    # En audit, le montant indicatif reste fondé sur le capital de simulation.
    # En mode marché, il dépend de la valorisation effective du portefeuille.
    allocation_capital = total_portfolio_value if can_trade else st.session_state["beginner_capital"]
    today_order = get_latest_trading_action(
        pred_return=float(last_row[st.session_state["beginner_model_col"]]),
        max_allowed_weight=float(last_row["max_allowed_weight"]),
        volatility_regime=str(last_row["volatility_regime"]),
        last_close=forecast_reference_price,
        capital=allocation_capital,
        transaction_cost_bps=st.session_state["beginner_tx_bps"],
        allow_short=False,
    )


    signal = client_signal(float(last_row[st.session_state["beginner_model_col"]]),
        1.5 * st.session_state["beginner_tx_bps"] / 10000, shares, wallet["cash"]) if can_trade else None
    monitor_portfolio("beginner", wallet, market_price, market_date, signal,
                      float(last_row["var_95_pct"]) if can_trade else None,
                      today_order["regime_volatilite"] if can_trade else None)
    attach_position_autorefresh(page, live_mode, uploaded, shares, market_checked_at)

    # ==============================================================================
    # ÉCRAN 1 : SIGNAL ET EXÉCUTION MANUELLE (LONG-ONLY)
    # ==============================================================================
    if page == "1. Recommandation du Jour":
        st.subheader("1. Recommandation du jour")
        st.caption(f"Séance de référence {forecast_date:%d/%m/%Y} · {forecast_source} · simulation Long-Only.")
        if not can_trade:
            st.warning("Cours ou prévision actualisée indisponible : aucune transaction de marché possible.")
        if wallet["deposits"] <= 0:
            st.info("Première utilisation ? Déposez votre budget virtuel dans « Mon Portefeuille & Performance » avant un premier achat.")

        h1, h2, h3 = st.columns(3)
        h1.metric("Cash disponible", show_money(wallet["cash"]))
        h2.metric("Parts XLE détenues", f"{shares:.6f}")
        h3.metric("Valeur du portefeuille", show_money(total_portfolio_value))
        render_position_pnl(shares, wallet["cost_basis"], market_price, market_date)

        prediction = float(last_row[st.session_state["beginner_model_col"]])
        threshold = 1.5 * st.session_state["beginner_tx_bps"] / 10000.0
        signal = client_signal(prediction, threshold, shares, wallet["cash"]) if can_trade else "INDISPONIBLE"
        var_rate = float(last_row["var_95_pct"])
        fee_rate = st.session_state["beginner_tx_bps"] / 10000.0
        budget_fraction = st.session_state["beginner_var_budget_pct"] / 100.0
        max_buy = math.floor((wallet["cash"] / (1 + fee_rate)) * 100) / 100
        target_exposure = None
        # Limites sur l'exposition totale, et non sur chaque nouvel achat isolément.
        if can_trade and np.isfinite(var_rate) and var_rate > 0:
            var_budget_usd = total_portfolio_value * budget_fraction
            cap_by_var = var_budget_usd / var_rate
            cap_by_garch = total_portfolio_value * float(last_row["max_allowed_weight"])
            target_exposure = min(total_portfolio_value, cap_by_var, cap_by_garch)
            suggested_buy = max(0.0, min(max_buy, target_exposure - current_position_value))
            suggested_buy = math.floor(suggested_buy * 100) / 100
        else:
            var_budget_usd = 0.0
            suggested_buy = 0.0

        status, operation, reason = beginner_decision_reason(
            prediction, threshold, shares, wallet["cash"], max_buy, can_trade, suggested_buy)
        context = decision_context(
            st.session_state["beginner_model_col"], forecast_date, market_date,
            prediction, threshold, last_row["volatility_regime"], var_rate,
            last_row["max_allowed_weight"], signal, status, operation,
            100 * target_exposure / total_portfolio_value
            if target_exposure is not None and total_portfolio_value > 0 else None,
            suggested_buy if operation == "ACHAT" else None, reason)
        decision_id = record_current_decision("beginner", wallet, context, can_trade)

        left, right = st.columns([1.4, 1])
        with left:
            if signal == "ACHETER":
                st.success("ACHETER XLE")
                st.write("Choisissez le montant à simuler, frais compris.")
            elif signal == "VENDRE":
                st.error("VENDRE XLE")
                st.write("Choisissez la quantité de parts à vendre.")
            elif signal == "CONSERVER":
                st.info("CONSERVER — aucune opération")
                st.write("Le portefeuille conserve ses parts; aucun achat ni vente n'est exécuté.")
            elif signal == "RESTER EN CASH / CONSERVER":
                st.info("AUCUN CASH DISPONIBLE — aucun achat")
            elif signal == "RESTER EN CASH":
                st.info("RESTER EN CASH — aucune opération")
                st.write("Aucune transaction à effectuer.")
            else:
                st.info("SIGNAL NON EXÉCUTABLE")

            if signal == "ACHETER" and can_trade:
                st.metric("Montant indicatif (VaR + GARCH)", f"{suggested_buy:,.2f} $")
                st.caption(f"Budget VaR estimé : {var_budget_usd:,.2f} $ · proposition ajustée aux parts déjà détenues.")
                buy_amount = st.number_input(
                    "Montant à acheter (hors frais, USD)", min_value=0.0,
                    value=float(suggested_buy), step=1.0, format="%.2f", key=f"buy_{len(wallet['history'])}_{suggested_buy}",
                )
                buy_amount = round(float(buy_amount), 2)
                fees = round(buy_amount * fee_rate, 2)
                valid_buy = buy_amount > 0 and buy_amount + fees <= wallet["cash"] + 1e-9
                st.write(f"Parts estimées : **{buy_amount / market_price:.6f} XLE**")
                st.write(f"Frais : **{fees:.2f} $** · Total débité : **{buy_amount + fees:.2f} $**")
                if buy_amount > suggested_buy:
                    st.warning("Le montant choisi dépasse la proposition de dimensionnement du risque.")
                if not valid_buy and buy_amount > 0:
                    st.warning("Cash insuffisant, frais compris.")
                if st.button("Confirmer l'achat simulé", type="primary", disabled=not valid_buy or decision_id is None or operation != "ACHAT", key=f"confirm_buy_{decision_id}", use_container_width=True):
                    if commit_wallet_operation(
                        wallet, decision_id=decision_id, action="ACHAT", amount=buy_amount, price=market_price,
                        fee_rate=fee_rate, model=st.session_state["beginner_model_col"], session_date=market_date,
                    ):
                        st.session_state["wallet_notice"] = (
                            "Premier achat enregistré. Le Simulateur de Stratégie est maintenant accessible dans la navigation."
                            if not has_first_purchase(wallet) else "Achat simulé enregistré."
                        )
                        st.rerun()
            elif signal == "VENDRE" and can_trade and shares > 0:
                sell_all = st.checkbox("Vendre toutes mes parts", value=False)
                sell_quantity = shares if sell_all else st.number_input(
                    "Quantité à vendre (XLE)", min_value=0.0, value=0.0,
                    step=0.01, format="%.6f", key=f"sell_{len(wallet['history'])}",
                )
                proceeds = round(float(sell_quantity) * market_price, 2)
                fee = round(proceeds * fee_rate, 2)
                valid_sell = 0 < sell_quantity <= shares + 1e-9 and proceeds > 0
                st.write(f"Montant net récupéré : **{proceeds - fee:,.2f} $**")
                if sell_quantity > shares:
                    st.warning("Impossible de vendre plus de parts que vous n'en détenez.")
                if st.button("Confirmer la vente simulée", type="primary", disabled=not valid_sell or decision_id is None or operation != "VENTE", key=f"confirm_sell_{decision_id}", use_container_width=True):
                    if commit_wallet_operation(
                        wallet, decision_id=decision_id, action="VENTE", quantity=sell_quantity, price=market_price,
                        fee_rate=fee_rate, model=st.session_state["beginner_model_col"], session_date=market_date,
                    ):
                        st.session_state["wallet_notice"] = "Vente simulée enregistrée."
                        st.rerun()

            render_decision_refusal("beginner", wallet, decision_id, context)
            if "wallet_notice" in st.session_state:
                st.success(st.session_state.pop("wallet_notice"))

        with right:
            st.metric("Dernier cours XLE", f"{market_price:.2f} $" if market_price is not None else "Indisponible")
            st.metric("Rendement prévu t+1", f"{prediction * 100:+.3f} %")
            st.metric("VaR 95 % XLE (estimée)", f"{var_rate * 100:.2f} %")
            st.caption("La VaR n'est pas une perte maximale garantie. Aucune opération réelle.")
            vol_pct = float(last_row["garch_vol_next"] * 100)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=vol_pct, number={"suffix": " %"},
                title={"text": "Volatilité GARCH prévue"},
                gauge={"axis": {"range": [0, max(4, vol_pct * 1.2)]},
                       "bar": {"color": "#1e293b"},
                       "steps": [
                           {"range": [0, 1.5], "color": "#86efac"},
                           {"range": [1.5, 2.5], "color": "#fde047"},
                           {"range": [2.5, 4], "color": "#fca5a5"},
                       ]},
            ))
            fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
            with st.expander("Détails de la prévision"):
                st.write(f"Modèle actif : {st.session_state['beginner_model_col']}")
                st.write(f"Seuil de signal : {threshold * 100:.3f} %")
                if reference_close is not None:
                    st.write(f"Clôture de référence : {reference_close:.2f} $")
                    st.write(f"Prix cible estimé : {today_order['prix_cible_usd']:.2f} $")
                st.write(f"Régime GARCH : {last_row['volatility_regime']}")


    # ==============================================================================
    # ÉCRAN 2 : PORTEFEUILLE VIRTUEL ET SUIVI DES TRANSACTIONS
    # ==============================================================================
    elif page == "2. Mon Portefeuille & Performance":
        st.subheader("2. Mon Portefeuille & Performance")
        st.caption("Argent virtuel uniquement · portefeuille et opérations sauvegardés dans data/portfolio.db.")

        pnl_usd = total_portfolio_value - wallet["deposits"]
        pnl_pct = pnl_usd / wallet["deposits"] * 100.0 if wallet["deposits"] > 0 and np.isfinite(pnl_usd) else None
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valeur totale", show_money(total_portfolio_value),
                  f"{pnl_usd:+,.2f} $ depuis les dépôts" if np.isfinite(pnl_usd) else None)
        c2.metric("Cash disponible", show_money(wallet["cash"]))
        c3.metric("Valeur XLE", show_money(current_position_value), f"{shares:.6f} parts")
        c4.metric("Dernier cours XLE", f"{market_price:.2f} $" if market_price is not None else "Indisponible")
        st.metric("Dépôts cumulés", show_money(wallet["deposits"]))
        render_position_pnl(shares, wallet["cost_basis"], market_price, market_date,
                            realized_pnl=wallet["realized_pnl"])
        if pnl_pct is not None:
            st.caption(f"Gain net / total déposé : {pnl_pct:+.2f} % (ratio simple, pas un rendement ajusté des flux).")
        if market_price is None and shares > 0:
            st.warning("Impossible de valoriser les positions ouvertes sans cours du marché.")

        st.divider()
        with st.form("deposit_form"):
            st.markdown("#### Déposer de l'argent virtuel")
            amount = st.number_input("Montant du dépôt (USD)", min_value=0.0, value=0.0, step=50.0)
            if st.form_submit_button("Ajouter au portefeuille", type="primary"):
                if commit_wallet_operation(wallet, action="DEPOT", amount=amount, snapshot_price=market_price, snapshot_date=market_date):
                    st.session_state["wallet_notice"] = "Dépôt enregistré. Choisissez une stratégie dans la page Recommandation du Jour."
                    st.rerun()
        if "wallet_notice" in st.session_state:
            st.success(st.session_state.pop("wallet_notice"))

        if wallet["deposits"] <= 0:
            st.info("Votre portefeuille commence à 0 $. Déposez le budget virtuel de votre choix.")
        elif shares <= 0:
            st.info("Aucune part XLE détenue. Vous pouvez uniquement acheter lorsqu'un signal valide ACHETER apparaît.")
        else:
            st.caption("Pour vendre tout ou partie des parts détenues, attendez le signal VENDRE dans la page Recommandation du Jour.")

        if np.isfinite(current_position_value) and total_portfolio_value > 0:
            st.markdown("#### Répartition du portefeuille")
            fig = go.Figure(go.Pie(
                labels=["Cash", "Valeur XLE"],
                values=[wallet["cash"], current_position_value],
                hole=0.65, marker_colors=["#64748b", "#2563eb"],
            ))
            fig.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        render_portfolio_history_and_report("beginner", wallet, market_price, market_date)

        st.markdown("#### Historique des parts détenues")
        if wallet["history"]:
            history = pd.DataFrame(wallet["history"])
            dates = pd.to_datetime(history["Date"], utc=True, format="mixed")
            qty_fig = go.Figure(go.Scatter(
                x=dates, y=history["Parts après"], mode="lines+markers",
                line_shape="hv", name="Parts XLE", line=dict(color="#2563eb", width=3),
            ))
            qty_fig.update_layout(height=300, xaxis_title="Date de l'opération", yaxis_title="Parts XLE",
                                  margin=dict(t=15, b=15, l=15, r=15))
            st.plotly_chart(qty_fig, use_container_width=True)
            st.markdown("#### Journal des opérations")
            st.dataframe(history.iloc[::-1], use_container_width=True, hide_index=True)
            st.download_button("Exporter les transactions (CSV)",
                               history.to_csv(index=False).encode("utf-8-sig"),
                               "transactions_portefeuille.csv", "text/csv", key="download_wallet_history")
        else:
            st.info("Aucune opération pour le moment.")


    # ==============================================================================
    # ÉCRAN 4 : ALERTES & EXPLORATEUR DE RISQUE (RISK & ALERTS)
    # ==============================================================================
    elif page == "4. Alertes & Explorateur de Risque":
        st.subheader("4. Alertes & Explorateur de Risque")

        col_r1, col_r2 = st.columns(2)
        regime = today_order["regime_volatilite"]
        var_pct = float(last_row["var_95_pct"] * 100)
        var_usd = float(last_row["var_95_pct"] * current_position_value)

        with col_r1:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.caption("ÉTAT DU RISQUE ACTUEL (MOTEUR GARCH)")
            if regime == "Calme":
                st.success("☀️ Météo du marché : Grand Soleil (Régime Calme)")
            else:
                st.warning("⛈️ Météo du marché : Tempête détectée (Régime Turbulent — B04)")
            st.metric("Seuil de perte estimé (VaR 95 %)", f"{var_pct:.2f} %", f"≈ {var_usd:,.0f} $ sur les parts détenues" if np.isfinite(var_usd) else "Capital non valorisé")
            st.caption("La perte réelle peut dépasser cette estimation.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_r2:
            render_alert_preferences("beginner")

        st.markdown("### Questions fréquentes (Guide débutant)")
        with st.expander("Comment le robot me protège-t-il contre les krachs ?"):
            st.write(
                "Le modèle mathématique **GARCH(1,1)** mesure chaque soir la nervosité du marché. "
                "Dès que la volatilité augmente, le moteur peut réduire le montant indicatif. Aucune transaction automatique n’est effectuée."
            )
        with st.expander("Que faire quand le robot affiche 'RESTER EN CASH' ?"):
            st.write(
                "Le signal ne déclenche aucune transaction. Sans parts détenues, la vente est impossible. Si des parts sont détenues et que le signal est neutre, elles sont conservées."
            )
        with st.expander("Sur quels indices l'Intelligence Artificielle base-t-elle ses décisions ?"):
            top_5 = dict(list(feat_imp.items())[:5])
            st.write("Voici les 5 indicateurs qui pèsent le plus dans les décisions actuelles du modèle :")
            if top_5:
                st.bar_chart(pd.Series(top_5, name="Importance (%)"))
            else:
                st.caption("Aucune importance de variables disponible pour ce modèle.")


def render_advanced_mode(page, live_mode, uploaded):
    # Initialisation de l’état de session (portefeuille virtuel à 100 000 $)
    if "capital" not in st.session_state:
        st.session_state["capital"] = 100000.0
    if "cash_balance" not in st.session_state:
        st.session_state["cash_balance"] = 100000.0
    if "shares_held" not in st.session_state:
        st.session_state["shares_held"] = 0.0
    if "entry_price" not in st.session_state:
        st.session_state["entry_price"] = 0.0
    if "trade_history" not in st.session_state:
        st.session_state["trade_history"] = []
    if "advanced_initial_capital" not in st.session_state:
        st.session_state["advanced_initial_capital"] = float(st.session_state["capital"])
    if "advanced_cost_basis" not in st.session_state:
        prior_shares = float(st.session_state["shares_held"])
        st.session_state["advanced_cost_basis"] = prior_shares * float(st.session_state["entry_price"])
        st.session_state["advanced_realized_pnl"] = (
            float(st.session_state["cash_balance"]) + st.session_state["advanced_cost_basis"]
            - st.session_state["advanced_initial_capital"]
        ) if st.session_state["trade_history"] else 0.0
        st.session_state["advanced_basis_estimated"] = bool(st.session_state["trade_history"])
    if "model_col" not in st.session_state:
        st.session_state["model_col"] = "pred_ml_random_forest"
    if "tx_bps" not in st.session_state:
        st.session_state["tx_bps"] = 10.0
    if "allow_short" not in st.session_state:
        st.session_state["allow_short"] = False
    if "risk_mult" not in st.session_state:
        st.session_state["risk_mult"] = 1.0


    try:
        initial = {**empty_portfolio(st.session_state["advanced_initial_capital"]),
                   "cash": st.session_state["cash_balance"], "shares": st.session_state["shares_held"],
                   "cost_basis": st.session_state["advanced_cost_basis"],
                   "realized_pnl": st.session_state["advanced_realized_pnl"],
                   "legacy_estimate": st.session_state["advanced_basis_estimated"],
                   "history": st.session_state["trade_history"]}
        wallet = get_portfolio_store().get_or_create("advanced", initial)
        sync_advanced_wallet(wallet)
        restore_preferences("advanced", ADVANCED_PREFS)
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        st.error(f"Impossible de lire le portefeuille SQLite : {exc}")
        st.stop()

    # Actualisation manuelle des deux sources (cours et prévisions).
    if st.sidebar.button("Actualiser les données et la prévision"):
        load_xle_market_prices.clear()
        load_live_updated_pipeline.clear()
        st.rerun()

    market_price = None
    market_date = None
    market_prices = None
    market_checked_at = None
    if live_mode and uploaded is None:
        try:
            market_prices, market_checked_at = load_xle_market_prices()
            market_price = float(market_prices.iloc[-1])
            market_date = market_prices.index[-1]
            st.sidebar.metric("Dernier cours XLE disponible", f"{market_price:.2f} USD")
            st.sidebar.caption(f"Séance : {market_date:%d/%m/%Y} — Yahoo Finance")
            st.sidebar.caption(f"Consultation : {market_checked_at:%d/%m/%Y %H:%M} (New York)")
            st.sidebar.caption("Cours potentiellement différé; la séance du jour peut être en cours.")
        except Exception as exc:
            st.sidebar.warning("Cours XLE du marché indisponible.")
            st.sidebar.caption(f"{type(exc).__name__}: {exc}")
    else:
        st.sidebar.caption("Cours du marché désactivé en mode audit/CSV.")

    forecast_source = "Historique gelé"
    live_failed = False
    latest_row = None
    if uploaded is not None:
        df_data, merged = process_uploaded_csv(uploaded)
        feat_imp = {}
        if st.session_state["model_col"] not in merged.columns:
            st.session_state["model_col"] = "pred_ml_random_forest"
        forecast_source = "Historique CSV"
        st.sidebar.success("Dataset CSV chargé")
    else:
        df_data, merged, feat_imp = load_default_pipeline_outputs()
        if live_mode:
            try:
                df_data, latest_row, live_importance = load_live_updated_pipeline(
                    st.session_state["model_col"]
                )
                feat_imp = live_importance
                forecast_source = "Prévision recalculée"
                st.sidebar.success(f"Dernière séance disponible : {latest_row.name:%Y-%m-%d}")
            except Exception as exc:
                live_failed = True
                st.sidebar.warning("Prévision en direct indisponible. Affichage historique uniquement.")
                st.sidebar.caption(f"Cause : {type(exc).__name__}: {exc}")
        else:
            st.sidebar.caption("Mode Audit Historique (Gelé D02)")

    working_merged = merged.copy()
    working_merged["max_allowed_weight"] = (working_merged["max_allowed_weight"] * st.session_state["risk_mult"]).clip(0.0, 1.0)

    if latest_row is not None:
        last_row = latest_row.copy()
        last_row["max_allowed_weight"] = float(np.clip(
            last_row["max_allowed_weight"] * st.session_state["risk_mult"], 0.0, 1.0
        ))
    else:
        last_row = working_merged.iloc[-1]
    forecast_date = last_row.name
    # La prévision est calculée sur des données ajustées. Pour son prix cible,
    # employer si possible le cours non ajusté de la séance de référence t.
    last_close = float(df_data.loc[forecast_date, "XLE_Close"])
    reference_close = None
    if latest_row is not None and market_prices is not None:
        reference_close = market_prices.get(pd.Timestamp(forecast_date).normalize())
        if reference_close is not None:
            reference_close = float(reference_close)
    forecast_reference_price = reference_close if reference_close is not None else last_close

    st.sidebar.caption(f"Date de la prévision : {forecast_date:%Y-%m-%d}")
    st.sidebar.caption(f"Source : {forecast_source}")

    # Valorisation du portefeuille exclusivement avec le cours de marché.
    # Si aucune cotation n'est disponible, on ne substitue pas un vieux cours.
    shares = float(st.session_state["shares_held"])
    current_position_value = (
        shares * market_price if market_price is not None
        else (0.0 if shares == 0 else float("nan"))
    )
    total_portfolio_value = st.session_state["cash_balance"] + current_position_value
    can_trade = (
        live_mode and uploaded is None and not live_failed
        and latest_row is not None and market_price is not None
        and market_date >= pd.Timestamp(forecast_date).normalize()
        and not st.session_state["allow_short"]
    )

    # En audit, le montant indicatif reste fondé sur le capital de simulation.
    # En mode marché, il dépend de la valorisation effective du portefeuille.
    allocation_capital = total_portfolio_value if can_trade else st.session_state["capital"]
    today_order = get_latest_trading_action(
        pred_return=float(last_row[st.session_state["model_col"]]),
        max_allowed_weight=float(last_row["max_allowed_weight"]),
        volatility_regime=str(last_row["volatility_regime"]),
        last_close=forecast_reference_price,
        capital=allocation_capital,
        transaction_cost_bps=st.session_state["tx_bps"],
        allow_short=st.session_state["allow_short"],
    )


    fresh_forecast = (live_mode and uploaded is None and not live_failed and latest_row is not None
                      and market_price is not None and market_date >= pd.Timestamp(forecast_date).normalize())
    monitor_portfolio("advanced", wallet, market_price, market_date,
                      today_order["action"] if fresh_forecast else None,
                      float(last_row["var_95_pct"]) if fresh_forecast else None,
                      today_order["regime_volatilite"] if fresh_forecast else None)
    attach_position_autorefresh(page, live_mode, uploaded, shares, market_checked_at)

    # ==============================================================================
    # ÉCRAN 1 : RECOMMANDATION DU JOUR (TODAY'S ORDER)
    # ==============================================================================
    if page == "1. Recommandation du Jour":
        st.subheader(f"1. Signal simulé à partir de la séance du {forecast_date:%d/%m/%Y}")
        st.caption(f"{forecast_source} — portefeuille virtuel, sans ordre réel.")
        if not can_trade:
            st.info("Montants indicatifs sur le capital de simulation. Les ordres sont désactivés.")
        if market_price is not None:
            st.metric("Dernier cours XLE disponible (marché)", f"{market_price:.2f} $")
            st.caption(f"Séance : {market_date:%d/%m/%Y} — Yahoo Finance, cours potentiellement différé.")
        render_position_pnl(
            shares, st.session_state["advanced_cost_basis"], market_price, market_date,
            legacy_estimate=st.session_state["advanced_basis_estimated"],
        )
        if "advanced_wallet_notice" in st.session_state:
            st.success(st.session_state.pop("advanced_wallet_notice"))

        prediction = float(last_row[st.session_state["model_col"]])
        threshold = 1.5 * st.session_state["tx_bps"] / 10000.0
        rebalance = calculate_advanced_rebalance(
            wallet["cash"], wallet["shares"], wallet["cost_basis"], today_order["montant_investi_usd"],
            market_price, st.session_state["tx_bps"] / 10000.0) if can_trade else None
        status, operation, reason = advanced_decision_reason(
            prediction, threshold, st.session_state["allow_short"], rebalance)
        context = decision_context(
            st.session_state["model_col"], forecast_date, market_date, prediction, threshold,
            last_row["volatility_regime"], last_row["var_95_pct"], last_row["max_allowed_weight"],
            today_order["action"], status, operation, today_order["allocation_pct"],
            rebalance["amount"] if operation is not None else None, reason)
        decision_id = record_current_decision("advanced", wallet, context, fresh_forecast)

        col_left, col_right = st.columns([1.4, 1])

        with col_left:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.caption("CONSEIL DU JOUR")
            st.markdown(f"### {today_order['action']}")
            c1, c2 = st.columns(2)
            c1.metric("Allocation recommandée", f"{today_order['allocation_pct']} %", f"{today_order['montant_investi_usd']:,.0f} $")
            c2.metric("Cash de sécurité", f"{100 - today_order['allocation_pct']:.1f} %", f"{today_order['cash_conserve_usd']:,.0f} $")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.markdown("**Exécution de la réallocation simulée**")
            b1, b2, b3 = st.columns(3)
            if b1.button("Copier l'Ordre", use_container_width=True):
                st.toast(f"Ordre copié : {today_order['action']} | {today_order['montant_investi_usd']:,.0f} $")
            with b2.popover("Voir les Détails", use_container_width=True):
                if reference_close is not None:
                    st.write(f"- **Clôture de référence (non ajustée) :** {reference_close:.2f} $")
                    st.write(f"- **Prix prédit à la prochaine clôture :** {today_order['prix_cible_usd']:.2f} $")
                else:
                    st.write(f"- **Cours historique de référence :** {last_close:.2f} $")
                    st.write("- **Prix cible de marché :** indisponible (clôture non ajustée absente).")
                st.write(f"- **Rendement prévu :** {today_order['rendement_prevu_pct']:+.3f} %")
                st.write(f"- **Modèle actif :** `{st.session_state['model_col']}`")
                st.write(f"- **Seuil de déclenchement :** {1.5 * st.session_state['tx_bps'] / 100:.3f} %")
                st.write(f"- **Date de calcul :** {forecast_date:%d/%m/%Y}")
            if b3.button("Simuler cet ordre dans mon portefeuille", type="primary", use_container_width=True, disabled=not can_trade or decision_id is None or operation is None, key=f"confirm_rebalance_{decision_id}"):
                try:
                    changed = commit_advanced_rebalance(
                        today_order["montant_investi_usd"], market_price, market_date,
                        today_order["action"], decision_id=decision_id,
                    )
                    if changed:
                        st.session_state["advanced_wallet_notice"] = "Ordre simulé enregistré."
                        st.rerun()
                    else:
                        st.info("L'allocation cible est déjà atteinte.")
                except (ValueError, sqlite3.Error, OSError) as exc:
                    st.error(f"Ordre non exécuté : {exc}")
            render_decision_refusal("advanced", wallet, decision_id, context)
            if not can_trade:
                st.warning("Ordre désactivé : le mode marché, un cours disponible et une prévision actualisée en Long-Only sont nécessaires.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            if "ACHETER" in today_order["action"]:
                st.markdown('<div class="action-buy">Acheter XLE à l\'ouverture / clôture</div>', unsafe_allow_html=True)
            elif "VENDRE" in today_order["action"]:
                st.markdown('<div class="action-sell">Vendre / Couvrir la position</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="action-cash">Allocation cible : 0 % XLE</div>', unsafe_allow_html=True)

            st.write("")
            vol_pct = float(last_row["garch_vol_next"] * 100)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=vol_pct,
                    number={"suffix": " %"},
                    title={"text": f"Niveau de risque : {today_order['regime_volatilite']}"},
                    gauge={
                        "axis": {"range": [0, 4]},
                        "bar": {"color": "#1e293b"},
                        "steps": [
                            {"range": [0, 1.5], "color": "#86efac"},
                            {"range": [1.5, 2.5], "color": "#fde047"},
                            {"range": [2.5, 4.0], "color": "#fca5a5"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)


    # ==============================================================================
    # ÉCRAN 2 : MON PORTEFEUILLE & PERFORMANCE (CARNET RÉEL DE L'UTILISATEUR)
    # ==============================================================================
    elif page == "2. Mon Portefeuille & Performance":
        st.subheader("2. Mon Portefeuille & Performance")

        initial = st.session_state["advanced_initial_capital"]
        pnl_usd = total_portfolio_value - initial
        pnl_pct = (pnl_usd / initial) * 100.0 if initial > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valeur Totale du Portefeuille", show_money(total_portfolio_value),
                  f"{pnl_usd:+,.2f} $ ({pnl_pct:+.2f} %)" if np.isfinite(pnl_usd) else None)
        c2.metric("Cash Disponible (Sécurité)", f"{st.session_state['cash_balance']:,.2f} $")
        c3.metric("Valeur Investie en XLE", show_money(current_position_value), f"{st.session_state['shares_held']:.2f} parts")
        c4.metric("Dernier cours XLE", f"{market_price:.2f} $" if market_price is not None else "Indisponible")
        if market_date is not None:
            st.caption(f"Valorisation au cours Yahoo Finance de la séance du {market_date:%d/%m/%Y} (potentiellement différé).")
        else:
            st.warning("Cours du marché indisponible : la valorisation de toute position ouverte est suspendue.")

        render_position_pnl(
            shares, st.session_state["advanced_cost_basis"], market_price, market_date,
            realized_pnl=st.session_state["advanced_realized_pnl"],
            legacy_estimate=st.session_state["advanced_basis_estimated"],
        )
        if "advanced_wallet_notice" in st.session_state:
            st.success(st.session_state.pop("advanced_wallet_notice"))

        st.divider()
        col_act, col_hist = st.columns([1, 1.5])

        with col_act:
            st.markdown("**Passer une action manuelle**")
            if st.button("Tout vendre et repasser 100 % en Cash", use_container_width=True, disabled=market_price is None or not live_mode or uploaded is not None):
                if st.session_state["shares_held"] > 0:
                    try:
                        if commit_advanced_rebalance(0.0, market_price, market_date, "CLÔTURE TOTALE (CASH)"):
                            st.session_state["advanced_wallet_notice"] = "Vente simulée enregistrée."
                            st.rerun()
                    except (ValueError, sqlite3.Error, OSError) as exc:
                        st.error(f"Vente non exécutée : {exc}")
            with st.form("advanced_deposit_form"):
                amount = st.number_input("Dépôt virtuel supplémentaire (USD)", min_value=0.0, value=0.0, step=50.0)
                if st.form_submit_button("Ajouter au portefeuille"):
                    try:
                        updated = apply_wallet_operation(wallet, action="DEPOT", amount=amount)
                        saved = get_portfolio_store().commit("advanced", wallet["revision"], updated,
                            [updated["history"][-1]], price=market_price, date=market_date)
                        sync_advanced_wallet(saved)
                        st.session_state["advanced_wallet_notice"] = "Dépôt enregistré."
                        st.rerun()
                    except (ValueError, sqlite3.Error, OSError) as exc:
                        st.error(str(exc))
            confirm_reset = st.checkbox("Confirmer la suppression du journal, des valorisations et des alertes de ce mode")
            if st.button("Réinitialiser le portefeuille à 100 000 $", use_container_width=True, disabled=not confirm_reset):
                try:
                    saved = get_portfolio_store().commit("advanced", wallet["revision"], empty_portfolio(100000),
                        price=market_price, date=market_date, reset=True)
                    sync_advanced_wallet(saved)
                    st.rerun()
                except (ValueError, sqlite3.Error, OSError) as exc:
                    st.error(f"Réinitialisation impossible : {exc}")


        with col_hist:
            st.markdown("**Historique de mes opérations exécutées**")
            if len(st.session_state["trade_history"]) == 0:
                st.info("Aucune opération exécutée pour le moment.")
            else:
                trade_history = pd.DataFrame(st.session_state["trade_history"])
                st.dataframe(trade_history, use_container_width=True)
                st.download_button("Exporter les opérations (CSV)",
                                   trade_history.to_csv(index=False).encode("utf-8-sig"),
                                   "transactions_simulation.csv", "text/csv", key="download_advanced_history")


        render_portfolio_history_and_report("advanced", wallet, market_price, market_date)

    # ==============================================================================
    # ÉCRAN 3 : SIMULATEUR DE STRATÉGIE (CRASH-TEST HISTORIQUE D06)
    # ==============================================================================
    elif page == "3. Simulateur de Stratégie":
        st.subheader("3. Simulateur de Stratégie (Crash-Test Historique)")
        st.caption("Backtest des prévisions historiques sauvegardées, distinct du moteur de prévision en direct.")

        bt_all = run_strategy_backtest(
            df_merged=working_merged,
            pred_col=st.session_state["model_col"],
            initial_capital=st.session_state["capital"],
            transaction_cost_bps=st.session_state["tx_bps"],
            allow_short=st.session_state["allow_short"],
            use_garch_sizing=True,
        )

        c_left, c_right = st.columns(2)
        with c_left:
            new_cap = st.number_input("Capital de départ du backtest ($) :", min_value=1000.0, max_value=10000000.0, value=float(st.session_state["capital"]), step=5000.0)
            prudence = st.select_slider("Niveau de prudence / Risque GARCH :", options=["Prudent", "Modéré", "Dynamique"], value="Modéré")
            new_bps = st.slider("Frais de transaction (%) :", min_value=0.0, max_value=0.50, value=float(st.session_state["tx_bps"] / 100.0), step=0.02)

        with c_right:
            mode_toggle = st.toggle("Mode Avancé (Autoriser la vente à découvert Long/Short)", value=st.session_state["allow_short"])
            model_choices = {
                "RandomForest (Recommandé - ML D05)": "pred_ml_random_forest",
                "HistGradientBoosting (ML D05)": "pred_ml_hist_gb",
                "LSTM (Deep Learning D05)": "pred_dl_lstm",
                "GRU (Deep Learning D05)": "pred_dl_gru",
                "SARIMAX (Économétrie D03)": "pred_sarimax",
            }
            model_choices = {label: col for label, col in model_choices.items() if col in merged.columns}
            labels = list(model_choices)
            active_index = list(model_choices.values()).index(st.session_state["model_col"])
            chosen_label = st.selectbox("Modèle d'Intelligence Artificielle :", labels, index=active_index)

        if st.button("Appliquer ces réglages", type="primary", use_container_width=True):
            st.session_state["capital"] = new_cap
            st.session_state["tx_bps"] = new_bps * 100.0
            st.session_state["allow_short"] = mode_toggle
            st.session_state["model_col"] = model_choices[chosen_label]
            st.session_state["risk_mult"] = {"Prudent": 0.7, "Modéré": 1.0, "Dynamique": 1.3}[prudence]
            persist_preferences("advanced", ADVANCED_PREFS)
            st.rerun()

        st.divider()
        val_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "val"], st.session_state["capital"])
        test_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "test"], st.session_state["capital"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Capital Final Simulé (Val)", f"{val_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{val_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
        m2.metric("Baisse Max (Val)", f"{val_metrics.get('Max_Drawdown_Net_Pct', 0):.2f} %", f"vs {val_metrics.get('Max_Drawdown_BuyHold_Pct', 0):.2f} % marché")
        m3.metric("Capital Final Simulé (Test)", f"{test_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{test_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
        m4.metric("Ratio de Sharpe Net", f"{val_metrics.get('Sharpe_Ratio_Net', 0):.2f}", f"Win Rate : {val_metrics.get('Win_Rate_Jours_Actifs_Pct', 0):.1f} %")


    # ==============================================================================
    # ÉCRAN 4 : ALERTES & EXPLORATEUR DE RISQUE (RISK & ALERTS)
    # ==============================================================================
    elif page == "4. Alertes & Explorateur de Risque":
        st.subheader("4. Alertes & Explorateur de Risque")

        col_r1, col_r2 = st.columns(2)
        regime = today_order["regime_volatilite"]
        var_pct = float(last_row["var_95_pct"] * 100)
        var_usd = float(last_row["var_95_pct"] * current_position_value)

        with col_r1:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.caption("ÉTAT DU RISQUE ACTUEL (MOTEUR GARCH)")
            if regime == "Calme":
                st.success("☀️ Météo du marché : Grand Soleil (Régime Calme)")
            else:
                st.warning("⛈️ Météo du marché : Tempête détectée (Régime Turbulent — B04)")
            st.metric("Seuil de perte estimé (VaR 95 %)", f"{var_pct:.2f} %", f"≈ {var_usd:,.0f} $ sur les parts détenues" if np.isfinite(var_usd) else "Capital non valorisé")
            st.caption("La perte réelle peut dépasser cette estimation.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_r2:
            render_alert_preferences("advanced")

        st.markdown("### Questions fréquentes (Guide débutant)")
        with st.expander("Comment le robot me protège-t-il contre les krachs ?"):
            st.write(
                "Le modèle mathématique **GARCH(1,1)** mesure chaque soir la nervosité du marché. "
                 "Dès que la volatilité augmente (régime Turbulent), le modèle peut réduire le pourcentage d'argent proposé "
                "et propose une allocation en cash. Toute opération doit être confirmée."
            )
        with st.expander("Que faire quand le robot affiche 'RESTER EN CASH' ?"):
            st.write(
                "Ce signal signifie que le rendement prévu ne franchit pas le seuil, ou que la baisse prévue est incompatible avec le mode Long-Only. "
                "Dans cette simulation, la stratégie fixe l'allocation cible à 0 %."
            )
        with st.expander("Sur quels indices l'Intelligence Artificielle base-t-elle ses décisions ?"):
            top_5 = dict(list(feat_imp.items())[:5])
            st.write("Voici les 5 indicateurs qui pèsent le plus dans les décisions actuelles du modèle :")
            if top_5:
                st.bar_chart(pd.Series(top_5, name="Importance (%)"))
            else:
                st.caption("Aucune importance de variables disponible pour ce modèle.")


if user_mode == "Débutant":
    render_beginner_mode(page, live_mode, uploaded)
else:
    render_advanced_mode(page, live_mode, uploaded)
