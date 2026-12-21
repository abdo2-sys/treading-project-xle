import numpy as np
import pandas as pd
from src.strategy import compute_strategy_metrics, get_latest_trading_action, run_strategy_backtest


def test_transaction_costs_reduce_equity():
    """Vérifie que les frais de transaction réduisent bien le capital net par rapport au brut."""
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    merged = df_d05.join(df_d04[["max_allowed_weight", "volatility_regime"]], how="inner")

    bt = run_strategy_backtest(merged, pred_col="pred_ml_random_forest", transaction_cost_bps=10.0)

    assert not bt.empty
    assert (bt["tx_cost"] >= 0.0).all()
    assert bt["equity_net"].iloc[-1] <= bt["equity_gross"].iloc[-1]
    assert ((bt["weight"] >= 0.0) & (bt["weight"] <= 1.0)).all()


def test_latest_action_decision_logic():
    """Vérifie la logique des 3 décisions (Acheter, Vendre, Cash) pour Streamlit."""
    buy_res = get_latest_trading_action(0.01, 0.8, "Calme", 95.0, allow_short=False)
    assert buy_res["action"] == "ACHETER (LONG)"
    assert buy_res["allocation_pct"] == 80.0

    cash_res = get_latest_trading_action(0.0005, 0.8, "Turbulent", 95.0, allow_short=False)
    assert cash_res["action"] == "RESTER EN CASH"
    assert cash_res["allocation_pct"] == 0.0


def test_log_return_conversion_for_strategy_and_buy_hold():
    """+10 % puis -10 % : 100 000 -> 110 000 -> 99 000, hors frais."""
    df = pd.DataFrame({
        "split": ["val", "val"],
        "actual_next_ret": np.log([1.10, 0.90]),
        "prediction": [0.01, 0.01],
        "max_allowed_weight": [1.0, 1.0],
    })
    bt = run_strategy_backtest(df, "prediction", transaction_cost_bps=0)
    np.testing.assert_allclose(bt["actual_simple_ret"], [0.10, -0.10])
    np.testing.assert_allclose(bt["gross_strategy_ret"], [0.10, -0.10])
    np.testing.assert_allclose(bt["equity_net"], [110000, 99000])
    np.testing.assert_allclose(bt["equity_buy_hold"], [110000, 99000])
    metrics = compute_strategy_metrics(bt)
    assert metrics["Capital_Final_Net_USD"] == 99000
    assert metrics["Capital_Final_BuyHold_USD"] == 99000
    assert metrics["Rendement_Total_Net_Pct"] == -1.0


def test_fractional_weight_and_fees_use_simple_returns():
    """Les poids et frais s'appliquent aux rendements simples du marché."""
    df = pd.DataFrame({
        "split": ["val", "val"],
        "actual_next_ret": np.log([1.10, 0.90]),
        "prediction": [0.01, 0.01],
        "max_allowed_weight": [0.5, 0.5],
    })
    bt = run_strategy_backtest(df, "prediction", transaction_cost_bps=10)
    np.testing.assert_allclose(bt["gross_strategy_ret"], [0.05, -0.05])
    np.testing.assert_allclose(bt["tx_cost"], [0.0005, 0.0])
    np.testing.assert_allclose(bt["net_strategy_ret"], [0.0495, -0.05])
    np.testing.assert_allclose(bt["equity_net"], [104950, 99702.5])


def test_drawdown_includes_initial_capital():
    """La première perte ne doit pas être effacée du maximum drawdown."""
    df = pd.DataFrame({
        "split": ["test", "test"],
        "actual_next_ret": np.log([0.90, 1.0]),
        "prediction": [0.01, 0.01],
    })
    bt = run_strategy_backtest(df, "prediction", transaction_cost_bps=0)
    np.testing.assert_allclose(bt["drawdown_net"], [-0.10, -0.10])
    assert compute_strategy_metrics(bt)["Max_Drawdown_Net_Pct"] == -10.0
    assert compute_strategy_metrics(bt)["Max_Drawdown_BuyHold_Pct"] == -10.0
