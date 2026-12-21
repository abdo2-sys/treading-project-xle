"""Tests hors ligne: persistance, isolation, valorisation, alertes, rapport."""
import ast
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sqlite3
import pandas as pd
import numpy as np

from src.portfolio_storage import PortfolioStore, PortfolioConflict, empty_portfolio, safe_number
from src.portfolio_report import create_portfolio_pdf
from src.strategy import run_strategy_backtest, compute_strategy_metrics


class TestPortfolios(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "portfolio.db"
        self.store = PortfolioStore(self.path)
        self.b = self.store.get_or_create("beginner")
        self.a = self.store.get_or_create("advanced", empty_portfolio(100000))
        self.date = pd.Timestamp("2026-12-18")
        # Execute the pure domain functions actually used by Streamlit, without UI/network.
        tree = ast.parse((Path(__file__).resolve().parents[1]/"app"/"streamlit_app.py").read_text(encoding="utf-8"))
        names = {"apply_wallet_operation", "calculate_advanced_rebalance", "sync_advanced_wallet",
                 "commit_advanced_rebalance", "commit_wallet_operation", "has_first_purchase",
                 "compute_beginner_simulation", "simulate_alerts_in_test_db",
                 "beginner_decision_reason", "advanced_decision_reason", "decision_context", "decision_status"}
        functions = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        self.context = {"math":math,"pd":pd,"st":SimpleNamespace(session_state={},error=lambda s:None),
                        "get_portfolio_store":lambda:self.store,
                        "np":np, "sqlite3":sqlite3, "safe_number":safe_number, "PortfolioStore":PortfolioStore, "empty_portfolio":empty_portfolio,
                        "Path":Path, "TemporaryDirectory":tempfile.TemporaryDirectory,
                        "run_strategy_backtest":run_strategy_backtest,
                        "compute_strategy_metrics":compute_strategy_metrics}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "<app functions>", "exec"), self.context)


    def example_decision(self, signal="ACHETER", operation="ACHAT", status="EN_ATTENTE"):
        return self.context["decision_context"](
            "pred_ml_random_forest", self.date, self.date, .0085, .0015,
            "Calme", .02, .4, signal, status, operation, 40,
            400 if operation else None, "Exemple de test uniquement.")

    def test_decision_deduplication_and_no_action(self):
        d = self.example_decision()
        first = self.store.record_decision("beginner", self.b["revision"], d)
        self.assertEqual(first, self.store.record_decision("beginner", self.b["revision"], d))
        neutral = self.example_decision("RESTER EN CASH", None, "AUCUNE_OPERATION")
        second = self.store.record_decision("beginner", self.b["revision"], neutral)
        self.assertNotEqual(first, second)
        reopened = PortfolioStore(self.path)
        entries = reopened.decisions("beginner")
        self.assertEqual(len(entries), 2)
        self.assertEqual(self.context["decision_status"](entries[0]), "Aucune opération")
        self.assertEqual(self.context["decision_status"](entries[1]), "Sans réponse")
        self.assertEqual(reopened.decision_responses("beginner"), [])
        self.assertEqual(reopened.decisions("advanced"), [])

    def test_refusal_then_confirmation_and_transaction_link(self):
        apply = self.context["apply_wallet_operation"]
        deposit = apply(self.b, "DEPOT", amount=1000)
        wallet = self.store.commit("beginner", self.b["revision"], deposit, [deposit["history"][-1]])
        decision_id = self.store.record_decision("beginner", wallet["revision"], self.example_decision())
        self.assertTrue(self.store.refuse_decision("beginner", decision_id, wallet["revision"]))
        self.assertFalse(self.store.refuse_decision("beginner", decision_id, wallet["revision"]))
        self.assertEqual(self.store.load("beginner"), wallet)
        self.assertEqual(self.context["decision_status"](self.store.decisions("beginner")[0]), "Signal refusé")
        self.assertTrue(self.context["commit_wallet_operation"](
            wallet, decision_id=decision_id, action="ACHAT", amount=300, price=50, fee_rate=.001,
            session_date=self.date))
        latest = self.store.decisions("beginner")[0]
        self.assertEqual(latest["last_response"], "ACHAT")
        self.assertEqual(latest["response_count"], 2)
        self.assertEqual(latest["executed_amount"], 300)
        self.assertEqual(latest["executed_quantity"], 6)
        with self.store.connect() as con:
            transaction = con.execute("SELECT * FROM transactions WHERE id=?", (latest["transaction_id"],)).fetchone()
            self.assertEqual(transaction["mode"], "beginner")
            self.assertEqual(transaction["action"], "ACHAT")
        self.assertEqual([r["response"] for r in self.store.decision_responses("beginner")], ["ACHAT", "REFUS"])
        self.assertAlmostEqual(self.store.load("beginner")["cash"], 699.7)
        with self.assertRaises(PortfolioConflict):
            self.store.refuse_decision("beginner", decision_id, wallet["revision"])

    def test_decision_mismatch_and_rollback(self):
        decision_id = self.store.record_decision("beginner", self.b["revision"], self.example_decision())
        with self.assertRaises(ValueError):
            self.store.refuse_decision("advanced", decision_id, self.a["revision"])
        update = self.context["apply_wallet_operation"](self.b, "DEPOT", amount=100)
        with self.assertRaises(ValueError):
            self.store.commit("beginner", self.b["revision"], update, [update["history"][-1]], decision_id=decision_id)
        self.assertEqual(self.store.load("beginner"), self.b)
        self.assertEqual(self.store.decision_responses("beginner"), [])
        neutral = self.store.record_decision("beginner", self.b["revision"],
                        self.example_decision("CONSERVER", None, "AUCUNE_OPERATION"))
        with self.assertRaises(ValueError):
            self.store.refuse_decision("beginner", neutral, self.b["revision"])

    def test_advanced_reallocation_decision_and_mode_reset(self):
        st = self.context["st"]
        st.session_state["tx_bps"] = 10
        self.context["sync_advanced_wallet"](self.a)
        b_id = self.store.record_decision("beginner", self.b["revision"], self.example_decision())
        self.store.refuse_decision("beginner", b_id, self.b["revision"])
        buy_id = self.store.record_decision("advanced", self.a["revision"], self.example_decision())
        self.assertTrue(self.context["commit_advanced_rebalance"](1000, 50, self.date, "ACHETER (LONG)", decision_id=buy_id))
        wallet = self.store.load("advanced")
        sale_id = self.store.record_decision("advanced", wallet["revision"],
                    self.example_decision("RESTER EN CASH", "VENTE"))
        self.assertTrue(self.context["commit_advanced_rebalance"](0, 55, self.date, "RESTER EN CASH", decision_id=sale_id))
        entry = self.store.decisions("advanced")[0]
        self.assertEqual(entry["last_response"], "VENTE")
        self.assertEqual(entry["executed_quantity"], 20)
        self.assertEqual(entry["executed_amount"], 1100)
        self.store.commit("advanced", self.store.load("advanced")["revision"], empty_portfolio(100000), reset=True)
        self.assertEqual(self.store.decisions("advanced"), [])
        self.assertEqual(self.store.decision_responses("advanced"), [])
        self.assertEqual(len(self.store.decisions("beginner")), 1)
        self.assertEqual(len(self.store.decision_responses("beginner")), 1)

    def test_journal_schema_upgrade_preserves_wallet_and_transactions(self):
        deposit = self.context["apply_wallet_operation"](self.b, "DEPOT", amount=1000)
        saved = self.store.commit("beginner", self.b["revision"], deposit, [deposit["history"][-1]])
        # Simulate the previous SQLite schema without the two new tables.
        with self.store.connect() as con:
            con.execute("DROP TABLE decision_responses")
            con.execute("DROP TABLE decision_log")
        upgraded = PortfolioStore(self.path)
        self.assertEqual(upgraded.load("beginner"), saved)
        self.assertEqual(upgraded.load("advanced"), self.a)
        self.assertEqual(upgraded.decisions("beginner"), [])
        self.assertIsInstance(upgraded.record_decision("beginner", saved["revision"], self.example_decision()), int)

    def test_decision_explanation_matches_rules(self):
        begin = self.context["beginner_decision_reason"]
        adv = self.context["advanced_decision_reason"]
        self.assertEqual(begin(.0085,.0015,0,1000,999,True,400)[:2], ("EN_ATTENTE","ACHAT"))
        self.assertEqual(begin(-.0085,.0015,0,1000,999,True,0)[:2], ("AUCUNE_OPERATION",None))
        self.assertEqual(begin(-.0085,.0015,5,1000,999,True,0)[:2], ("EN_ATTENTE","VENTE"))
        self.assertEqual(begin(.0015,.0015,5,1000,999,True,0)[:2], ("AUCUNE_OPERATION",None))
        self.assertEqual(begin(.0085,.0015,0,0,0,True,0)[:2], ("AUCUNE_OPERATION",None))
        self.assertEqual(begin(.0085,.0015,0,1000,999,False,0)[:2], ("NON_EXECUTABLE",None))
        self.assertEqual(adv(.0085,.0015,False,{"action":"VENTE"})[:2], ("EN_ATTENTE","VENTE"))
        self.assertEqual(adv(-.0085,.0015,True,None)[:2], ("NON_EXECUTABLE",None))
        self.assertEqual(adv(0,.0015,False,{"action":"AUCUNE"})[:2], ("AUCUNE_OPERATION",None))

    def test_persistence_and_mode_isolation(self):
        apply = self.context["apply_wallet_operation"]
        deposit=apply(self.b,"DEPOT",amount=1000)
        wallet=self.store.commit("beginner",self.b["revision"],deposit,[deposit["history"][-1]])
        purchase=apply(wallet,"ACHAT",amount=400,price=50,fee_rate=.001,session_date=self.date)
        wallet=self.store.commit("beginner",wallet["revision"],purchase,[purchase["history"][-1]],50,self.date)
        self.assertAlmostEqual(wallet["cash"],599.60)
        self.assertEqual(wallet["shares"],8)
        self.assertAlmostEqual(wallet["cost_basis"],400.4)
        reopened=PortfolioStore(self.path)
        self.assertEqual(reopened.load("beginner"),wallet)
        self.assertEqual(reopened.load("advanced"),self.a)
        # New quote: position grows; fees and deposit accounted.
        self.assertTrue(reopened.record_market("beginner",55,self.date))
        self.assertFalse(reopened.record_market("beginner",55,self.date))
        self.assertFalse(reopened.record_market("beginner",None,self.date))
        latest=reopened.snapshots("beginner")[-1]
        self.assertAlmostEqual(latest["total_value"],1039.6)
        self.assertAlmostEqual(latest["total_pnl"],39.6)
        sale=apply(wallet,"VENTE",quantity=4,price=55,fee_rate=.001,session_date=self.date)
        sold=reopened.commit("beginner",wallet["revision"],sale,[sale["history"][-1]],55,self.date)
        self.assertEqual(sold["shares"],4)
        self.assertAlmostEqual(sold["realized_pnl"],19.58)
        self.assertEqual(len(sold["history"]),3)

    def test_advanced_rebalance_and_reset(self):
        st=self.context["st"]
        st.session_state["tx_bps"]=10
        self.context["sync_advanced_wallet"](self.a)
        self.assertTrue(self.context["commit_advanced_rebalance"](1000,50,self.date,"ACHETER (LONG)"))
        wallet=self.store.load("advanced")
        self.assertEqual(wallet["shares"],20)
        self.assertAlmostEqual(wallet["cash"],98999)
        self.assertAlmostEqual(wallet["cost_basis"],1001)
        self.assertTrue(self.context["commit_advanced_rebalance"](0,55,self.date,"RESTER EN CASH"))
        wallet=self.store.load("advanced")
        self.assertEqual(wallet["shares"],0)
        self.assertAlmostEqual(wallet["realized_pnl"],97.9)
        self.assertEqual(len(wallet["history"]),2)
        self.assertEqual(self.store.load("beginner"),self.b)
        reset=self.store.commit("advanced",wallet["revision"],empty_portfolio(100000),reset=True)
        self.assertEqual(reset["history"],[])
        self.assertEqual(len(self.store.snapshots("advanced")),1)
        self.assertEqual(self.store.load("beginner"),self.b)

    def test_conflict_rolls_back(self):
        self.store.commit("beginner",self.b["revision"],empty_portfolio(500))
        with self.assertRaises(PortfolioConflict):
            self.store.commit("beginner",self.b["revision"],empty_portfolio(900))
        self.assertEqual(self.store.load("beginner")["cash"],500)

    def test_migration_once_and_no_invented_quote(self):
        other=PortfolioStore(Path(self.tmp.name)/"migration.db")
        old={**empty_portfolio(1000),"cash":500,"shares":10,"cost_basis":500,
             "history":[{"Date":"2026-12-01","Action":"ACHAT","Quantité XLE":10}]}
        self.assertEqual(other.get_or_create("beginner",old)["shares"],10)
        self.assertEqual(other.get_or_create("beginner",old)["history"],old["history"])
        self.assertEqual(other.snapshots("beginner"),[])
        self.assertTrue(other.record_market("beginner",55,self.date))
        self.assertEqual(other.snapshots("beginner")[-1]["total_value"],1050)

    def test_alerts_and_preferences(self):
        self.store.set_alert_settings("beginner",{"gain_enabled":True,"gain_pct":5,
            "loss_enabled":True,"loss_pct":4,"signal_enabled":True,"risk_enabled":True,
            "risk_pct":2,"turbulent_enabled":True})
        self.assertEqual(self.store.evaluate_alerts("beginner","ACHETER",0,0,"Calme"),[])
        alerts=self.store.evaluate_alerts("beginner","VENDRE",6,3,"Turbulent")
        self.assertEqual(len(alerts),4)
        self.assertEqual(self.store.evaluate_alerts("beginner","VENDRE",6,3,"Turbulent"),[])
        self.assertEqual(self.store.evaluate_alerts("beginner",None,None,None,None),[])
        self.assertEqual(len(self.store.evaluate_alerts("beginner","VENDRE",-5,1,"Calme")),1)
        self.assertEqual(len(self.store.evaluate_alerts("beginner","VENDRE",6,1,"Calme")),1)
        self.assertEqual(self.store.alerts("advanced"),[])
        self.store.mark_alerts_read("beginner")
        self.assertTrue(all(a["is_read"] for a in self.store.alerts("beginner")))
        self.store.set_preferences("beginner",{"model":"LSTM"})
        self.assertEqual(PortfolioStore(self.path).get_preferences("beginner"),{"model":"LSTM"})
        self.assertEqual(self.store.get_preferences("advanced"),{})

    def test_simulator_unlock_after_confirmed_purchase(self):
        can_open = self.context["has_first_purchase"]
        apply = self.context["apply_wallet_operation"]
        self.assertFalse(can_open(self.b))
        deposit = apply(self.b, "DEPOT", amount=1000)
        wallet = self.store.commit("beginner", self.b["revision"], deposit, [deposit["history"][-1]])
        self.assertFalse(can_open(wallet))
        # A purchase prepared but not committed must not unlock the database-backed menu.
        pending = apply(wallet, "ACHAT", amount=400, price=50, fee_rate=.001, session_date=self.date)
        self.assertFalse(can_open(self.store.load("beginner")))
        wallet = self.store.commit("beginner", wallet["revision"], pending, [pending["history"][-1]], 50, self.date)
        self.assertTrue(can_open(wallet))
        self.assertTrue(can_open(PortfolioStore(self.path).load("beginner")))
        # All holdings sold: the historical purchase still unlocks the simulator.
        sale = apply(wallet, "VENTE", quantity=wallet["shares"], price=53, session_date=self.date)
        wallet = self.store.commit("beginner", wallet["revision"], sale, [sale["history"][-1]], 53, self.date)
        self.assertEqual(wallet["shares"], 0)
        self.assertTrue(can_open(PortfolioStore(self.path).load("beginner")))
        self.assertFalse(can_open(self.store.load("advanced")))

    def test_beginner_simulation_separate_periods_and_risk_limit(self):
        data = pd.DataFrame({
            "split": ["val", "val", "test", "test"],
            "actual_next_ret": np.log1p([.01, -.01, .02, .01]),
            "model": [.02, .02, .02, .02],
            "var_95_pct": [.04, .04, .04, .04],
            "max_allowed_weight": [.8, .8, .8, .8],
        }, index=pd.date_range("2024-12-30", periods=4))
        before = self.store.load("beginner")
        results = self.context["compute_beginner_simulation"](data, "model", 1000, 10, .02)
        self.assertEqual(set(results), {"val", "test"})
        for bt, metrics in results.values():
            self.assertTrue((bt["weight"] <= .5).all())
            self.assertAlmostEqual(bt["turnover"].iloc[0], .5)
            self.assertAlmostEqual(metrics["Capital_Final_Net_USD"], round(bt["equity_net"].iloc[-1], 2))
        self.assertEqual(self.store.load("beginner"), before)
        self.assertEqual(len(data.columns), 5)

    def test_alert_sandbox_no_real_data_changes(self):
        settings = {"gain_enabled":True, "gain_pct":5.0,
                    "loss_enabled":False, "signal_enabled":True,
                    "risk_enabled":True, "risk_pct":2.0, "turbulent_enabled":True}
        for mode in ("beginner", "advanced"):
            before = self.store.load(mode)
            real_alerts = self.store.alerts(mode)
            real_settings = self.store.get_alert_settings(mode)
            messages, repeated = self.context["simulate_alerts_in_test_db"](
                mode, settings, "RESTER EN CASH", "ACHETER", 6.0, 3.0, "Turbulent"
            )
            self.assertEqual(len(messages), 4)
            self.assertEqual(repeated, [])
            self.assertEqual(self.store.load(mode), before)
            self.assertEqual(self.store.alerts(mode), real_alerts)
            self.assertEqual(self.store.get_alert_settings(mode), real_settings)

    def test_pdf(self):
        report=create_portfolio_pdf("advanced",self.a,self.store.snapshots("advanced"),None,None)
        self.assertTrue(report.startswith(b"%PDF"))
        self.assertGreater(len(report),5000)


if __name__=="__main__":
    unittest.main()
