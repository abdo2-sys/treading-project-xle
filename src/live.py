"""Prévisions à t+1 pour la dernière séance, isolées du backtest gelé."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.features import build_causal_features, scale_features_causal

MODEL_NAMES = {
    "pred_ml_random_forest", "pred_ml_hist_gb", "pred_ml_svr",
    "pred_dl_lstm", "pred_dl_gru", "pred_dl_conv1d_bigru", "pred_sarimax",
}
RISK_COLS = ["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]


def read_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_market(raw, splits, now=None):
    """OHLCV synchronisés des deux actifs, sans bougie du jour non clôturée."""
    if raw.empty:
        raise ValueError("Yahoo Finance n'a renvoyé aucune donnée.")
    raw = raw.copy()
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    now = pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("America/New_York")
    else:
        now = now.tz_convert("America/New_York")
    today = now.tz_localize(None).normalize()
    # Marge conservatrice pour publication du cours de clôture.
    cutoff = today if now.hour * 60 + now.minute >= 16 * 60 + 30 else today - pd.Timedelta(days=1)
    raw = raw.loc[raw.index <= cutoff]
    df = pd.DataFrame(index=raw.index)
    for tk in ("XLE", "SPY"):
        for field in ("Open", "High", "Low", "Close", "Volume"):
            # yfinance group_by="column": premier niveau = mesure
            df[f"{tk}_{field}"] = pd.to_numeric(raw[field][tk], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    for tk in ("XLE", "SPY"):
        valid = (df[f"{tk}_Close"] > 0) & (df[f"{tk}_Open"] > 0)
        df = df.loc[valid]
    for tk in ("XLE", "SPY"):
        df[f"{tk}_ret_log"] = np.log(df[f"{tk}_Close"]).diff()
    df = df.dropna(subset=["XLE_ret_log", "SPY_ret_log"])
    df["split"] = "live"
    for part in ("train", "val", "test"):
        df.loc[splits[f"{part}_start"]:splits[f"{part}_end"], "split"] = part
    if not {"train", "val", "test"}.issubset(set(df["split"])):
        raise ValueError("Historique incomplet : Train, Validation et Test sont nécessaires.")
    return df


def causal_sarimax(df, order):
    """Un modèle pour y_t avec X_(t-1), donc forecast(t+1) avec X_t."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = df["XLE_ret_log"]
    known = pd.DataFrame({"vol_5d_lag": y.rolling(5).std()}, index=df.index)
    if "SPY_ret_log" in df:
        known["spy_ret_lag"] = df["SPY_ret_log"]
    lagged = known.shift(1).dropna()
    y_aligned = y.loc[lagged.index]
    train = df.loc[lagged.index, "split"].eq("train")
    if train.sum() < 30:
        raise ValueError("Historique d'apprentissage SARIMAX insuffisant.")
    fit = SARIMAX(
        y_aligned.loc[train].to_numpy(), exog=lagged.loc[train].to_numpy(),
        order=order, enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    result = SARIMAX(
        y_aligned.to_numpy(), exog=lagged.to_numpy(), order=order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).filter(fit.params)
    preds = pd.DataFrame(index=lagged.index)
    preds["split"] = df.loc[preds.index, "split"]
    preds["actual_next_ret"] = y.shift(-1).reindex(preds.index)
    preds["resid_sarimax"] = y_aligned.to_numpy() - np.asarray(result.fittedvalues)
    # Seule la dernière prévision, produite à partir des variables connues, est nécessaire.
    forecast = float(np.asarray(result.get_forecast(steps=1, exog=known.iloc[[-1]].to_numpy()).predicted_mean)[0])
    return preds, forecast


def prepare_live_features(df, risk):
    features, columns = build_causal_features(df, risk, include_unlabeled=True)
    # Ne pas utiliser la première cible d'une période suivante pendant l'entraînement
    # ou l'early stopping de la période précédente.
    crosses = df["split"].ne(df["split"].shift(-1))
    features.loc[crosses.reindex(features.index, fill_value=False), "target_next_ret"] = np.nan
    if features.empty or features.index[-1] != df.index[-1]:
        raise ValueError("Les variables explicatives de la dernière séance sont incomplètes.")
    scaled, _ = scale_features_causal(features, columns)
    return scaled, columns


def predict_selected(scaled, columns, cfg, model_col):
    """Entraîne uniquement le modèle sélectionné sur les périodes autorisées."""
    if model_col.startswith("pred_dl_"):
        from src.models.ml_dl import run_ml_and_dl_suite
        preds, importance = run_ml_and_dl_suite(
            scaled, columns, cfg, selected_models=[model_col], include_unlabeled=True,
        )
        if preds.empty or preds.index[-1] != scaled.index[-1]:
            raise ValueError("Séquence DL incomplète pour la dernière séance.")
        return float(preds.iloc[-1][model_col]), importance

    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.svm import SVR
    params = cfg["ml_dl"]["ml_models"]
    seed = cfg["ml_dl"]["seed"]
    constructors = {
        "pred_ml_random_forest": lambda: RandomForestRegressor(
            **params["random_forest"], random_state=seed, n_jobs=-1),
        "pred_ml_hist_gb": lambda: HistGradientBoostingRegressor(
            **params["hist_gradient_boosting"], random_state=seed),
        "pred_ml_svr": lambda: SVR(**params["svr"]),
    }
    model = constructors[model_col]()
    train = scaled["split"].eq("train") & scaled["target_next_ret"].notna()
    model.fit(scaled.loc[train, columns], scaled.loc[train, "target_next_ret"])
    prediction = float(model.predict(scaled.iloc[[-1]][columns])[0])
    importance = {}
    if hasattr(model, "feature_importances_"):
        importance = dict(sorted(
            zip(columns, (float(i * 100) for i in model.feature_importances_)),
            key=lambda pair: pair[1], reverse=True,
        ))
    return prediction, importance


def forecast_latest(df, model_col, root="."):
    """Retourne une ligne INÉDITE à la vraie date de clôture; cible future inconnue."""
    if model_col not in MODEL_NAMES:
        raise ValueError(f"Modèle non pris en charge : {model_col}")
    from src.risk import compute_garch_risk_metrics
    root = Path(root)
    with open(root / "reports/D03_econometrics/resultat_livrable_03.json", encoding="utf-8") as f:
        order = tuple(json.load(f)["diagnostics_econometriques"]["selected_arima_order"])
    causal_preds, sarimax_prediction = causal_sarimax(df, order)
    cfg_risk = read_config(root / "configs/risk_config.yaml")["risk"]
    # Le dernier résidu est connu à la clôture t : GARCH peut fournir sigma(t+1).
    risk, _ = compute_garch_risk_metrics(
        df, df_preds=causal_preds, residual_col="resid_sarimax",
        target_daily_vol=cfg_risk["target_daily_vol"],
        regime_quantile=cfg_risk["regime_quantile"],
        capital_initial=cfg_risk["capital_initial"],
    )
    date = df.index[-1]
    if date not in risk.index or not np.isfinite(risk.loc[date, ["garch_vol_next", "var_95_pct", "es_95_pct", "max_allowed_weight"]].astype(float)).all():
        raise ValueError("Risque GARCH indisponible pour la dernière séance.")
    if model_col == "pred_sarimax":
        prediction, importance = sarimax_prediction, {}
    else:
        scaled, columns = prepare_live_features(df, risk)
        cfg = read_config(root / "configs/ml_dl_config.yaml")
        prediction, importance = predict_selected(scaled, columns, cfg, model_col)
    if not np.isfinite(prediction):
        raise ValueError("Le modèle n'a pas produit de prévision valide.")
    row = risk.loc[date, RISK_COLS].copy()
    row[model_col] = prediction
    row["actual_next_ret"] = np.nan
    row["split"] = "live"
    row.name = date
    return row, importance
