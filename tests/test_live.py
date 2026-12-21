"""Régression : une prévision fraîche sans connaître r(t+1)."""
import unittest
import numpy as np
import pandas as pd
from src.live import normalize_market, prepare_live_features, predict_selected, read_config
from src.strategy import get_latest_trading_action


class TestLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2024-01-01", periods=160)
        x = 100 * np.exp(np.cumsum(rng.normal(0, .02, len(dates))))
        b = 400 * np.exp(np.cumsum(rng.normal(0, .01, len(dates))))
        raw = {}
        for tk, prices in [("XLE", x), ("SPY", b)]:
            for field, factor in [("Open", .999), ("High", 1.01), ("Low", .99), ("Close", 1)]:
                raw[field, tk] = factor * prices
            raw["Volume", tk] = rng.integers(1000, 10000, len(dates))
        cls.raw = pd.DataFrame(raw, index=dates)
        cls.dates = dates
        cls.splits = dict(
            train_start=str(dates[0].date()), train_end=str(dates[100].date()),
            val_start=str(dates[101].date()), val_end=str(dates[125].date()),
            test_start=str(dates[126].date()), test_end=str(dates[150].date()),
        )
        cls.df = normalize_market(cls.raw, cls.splits, now=dates[-1] + pd.Timedelta(hours=17))
        cls.risk = pd.DataFrame({"garch_vol_next": .015, "var_95_pct": .025}, index=cls.df.index)

    def test_excludes_incomplete_session(self):
        df = normalize_market(self.raw, self.splits, now=self.dates[-1] + pd.Timedelta(hours=12))
        self.assertEqual(df.index[-1], self.dates[-2])

    def test_latest_row_kept_without_future_target(self):
        scaled, cols = prepare_live_features(self.df, self.risk)
        self.assertEqual(scaled.index[-1], self.df.index[-1])
        self.assertTrue(pd.isna(scaled.iloc[-1]["target_next_ret"]))
        self.assertFalse(scaled[cols].isna().any().any())
        train_end = scaled.index[scaled["split"].eq("train")][-1]
        self.assertTrue(pd.isna(scaled.loc[train_end, "target_next_ret"]))

    def test_random_forest_uses_current_features(self):
        scaled, cols = prepare_live_features(self.df, self.risk)
        cfg = read_config("configs/ml_dl_config.yaml")
        # Petit modèle pour ce test de fonctionnement.
        cfg["ml_dl"]["ml_models"]["random_forest"]["n_estimators"] = 12
        p1, imp = predict_selected(scaled, cols, cfg, "pred_ml_random_forest")
        # Remplace les features de la dernière session par celles d'autres séances.
        # L'apprentissage reste identique; les prévisions doivent pouvoir varier.
        alternatives = []
        for idx in (35, 65, 85, 105):
            perturbed = scaled.copy()
            perturbed.loc[perturbed.index[-1], cols] = scaled.iloc[idx][cols].values
            p2, _ = predict_selected(perturbed, cols, cfg, "pred_ml_random_forest")
            alternatives.append(p2)
        self.assertTrue(np.isfinite(p1))
        self.assertTrue(imp)
        self.assertTrue(any(not np.isclose(p1, p2) for p2 in alternatives))

    def test_signal_threshold_unchanged(self):
        self.assertEqual(get_latest_trading_action(.0003, .8, "Calme", 70)["action"], "RESTER EN CASH")
        self.assertEqual(get_latest_trading_action(.002, .8, "Calme", 70)["action"], "ACHETER (LONG)")
        self.assertEqual(get_latest_trading_action(-.01, .8, "Calme", 70)["action"], "RESTER EN CASH")
        with self.assertRaises(ValueError):
            get_latest_trading_action(float("nan"), .8, "Calme", 70)


class TestLiveFrozenData(unittest.TestCase):
    def test_latest_actual_date_and_model_sensitivity(self):
        from src.data import load_frozen_data
        from src.live import forecast_latest
        df, _ = load_frozen_data()
        row, _ = forecast_latest(df, "pred_ml_random_forest")
        self.assertEqual(row.name, df.index[-1])
        self.assertTrue(np.isfinite(row["pred_ml_random_forest"]))
        self.assertTrue(pd.isna(row["actual_next_ret"]))
        self.assertTrue(np.isfinite(row["garch_vol_next"]))
        changed = df.copy()
        changed.loc[changed.index[-1], "XLE_Close"] *= 1.04
        changed.loc[changed.index[-1], "XLE_ret_log"] = np.log(
            changed["XLE_Close"].iloc[-1] / changed["XLE_Close"].iloc[-2])
        row_changed, _ = forecast_latest(changed, "pred_ml_random_forest")
        self.assertFalse(np.isclose(row["pred_ml_random_forest"], row_changed["pred_ml_random_forest"]))

    def test_sarimax_latest_forecast_is_finite(self):
        from src.data import load_frozen_data
        from src.live import forecast_latest
        df, _ = load_frozen_data()
        row, _ = forecast_latest(df, "pred_sarimax")
        self.assertEqual(row.name, df.index[-1])
        self.assertTrue(np.isfinite(row["pred_sarimax"]))


if __name__ == "__main__":
    unittest.main()
