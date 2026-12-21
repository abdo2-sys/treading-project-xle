"""Persistance SQLite de deux portefeuilles virtuels indépendants.

Tous les montants sont en USD; la quantité peut être fractionnaire.
Les alertes sont locales, évaluées lors des consultations, sans ordre automatique.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import hashlib
import math
from pathlib import Path
import sqlite3


MODES = {"beginner", "advanced"}
FIELDS = ("cash", "shares", "deposits", "cost_basis", "realized_pnl")
ALERT_DEFAULTS = {
    "signal_enabled": False, "gain_enabled": False, "gain_pct": 5.0,
    "loss_enabled": False, "loss_pct": 5.0,
    "risk_enabled": False, "risk_pct": 2.0,
    "turbulent_enabled": False,
}


class PortfolioConflict(ValueError):
    """Une autre session a modifié le portefeuille."""


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def safe_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


def market_day(value):
    if value is None:
        return None
    return str(value.date()) if hasattr(value, "date") else str(value)[:10]


def empty_portfolio(capital=0.0):
    return {"version": 1, "cash": float(capital), "shares": 0.0,
            "deposits": float(capital), "cost_basis": 0.0, "realized_pnl": 0.0,
            "legacy_estimate": False, "history": []}


class PortfolioStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS portfolios (
                mode TEXT PRIMARY KEY CHECK(mode IN ('beginner','advanced')),
                cash REAL NOT NULL CHECK(cash >= 0),
                shares REAL NOT NULL CHECK(shares >= 0),
                deposits REAL NOT NULL CHECK(deposits >= 0),
                cost_basis REAL NOT NULL CHECK(cost_basis >= 0),
                realized_pnl REAL NOT NULL,
                legacy_estimate INTEGER NOT NULL DEFAULT 0,
                revision INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL REFERENCES portfolios(mode),
                occurred_at TEXT NOT NULL,
                action TEXT NOT NULL,
                amount REAL, quantity REAL, price REAL, fees REAL,
                cash_after REAL, shares_after REAL, realized_pnl REAL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_transactions_mode ON transactions(mode,id);
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL REFERENCES portfolios(mode),
                recorded_at TEXT NOT NULL,
                market_date TEXT, market_price REAL,
                cash REAL NOT NULL, shares REAL NOT NULL,
                cost_basis REAL NOT NULL, deposits REAL NOT NULL,
                realized_pnl REAL NOT NULL, total_value REAL NOT NULL,
                total_pnl REAL NOT NULL, source TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_snapshots_mode ON portfolio_snapshots(mode,id);
            CREATE TABLE IF NOT EXISTS alert_settings (
                mode TEXT PRIMARY KEY REFERENCES portfolios(mode),
                settings_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alert_states (
                mode TEXT NOT NULL REFERENCES portfolios(mode),
                kind TEXT NOT NULL, state TEXT NOT NULL,
                PRIMARY KEY(mode,kind)
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL REFERENCES portfolios(mode),
                created_at TEXT NOT NULL, kind TEXT NOT NULL,
                message TEXT NOT NULL, is_read INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS ix_alerts_mode ON alerts(mode,id);
            CREATE TABLE IF NOT EXISTS preferences (
                mode TEXT PRIMARY KEY REFERENCES portfolios(mode),
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decision_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL REFERENCES portfolios(mode),
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                market_date TEXT,
                wallet_revision INTEGER NOT NULL,
                model TEXT NOT NULL,
                signal TEXT NOT NULL,
                prediction_pct REAL NOT NULL,
                threshold_pct REAL NOT NULL,
                regime TEXT NOT NULL,
                var_pct REAL,
                garch_limit_pct REAL,
                exposure_pct REAL,
                suggested_usd REAL,
                operation TEXT CHECK(operation IN ('ACHAT','VENTE') OR operation IS NULL),
                status TEXT NOT NULL CHECK(status IN ('EN_ATTENTE','AUCUNE_OPERATION','NON_EXECUTABLE')),
                reason TEXT NOT NULL,
                UNIQUE(mode,fingerprint)
            );
            CREATE INDEX IF NOT EXISTS ix_decision_mode ON decision_log(mode,id);
            CREATE TABLE IF NOT EXISTS decision_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL REFERENCES decision_log(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                response TEXT NOT NULL CHECK(response IN ('REFUS','ACHAT','VENTE')),
                transaction_id INTEGER REFERENCES transactions(id) ON DELETE SET NULL,
                amount REAL,
                quantity REAL
            );
            CREATE INDEX IF NOT EXISTS ix_decision_responses ON decision_responses(decision_id,id);
            """)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    @staticmethod
    def validate_mode(mode):
        if mode not in MODES:
            raise ValueError("Mode de portefeuille inconnu.")

    @staticmethod
    def validate_wallet(wallet):
        values = []
        for field in FIELDS:
            value = safe_number(wallet.get(field))
            if value is None or (field != "realized_pnl" and value < 0):
                raise ValueError(f"Valeur de portefeuille invalide : {field}")
            values.append(value)
        return values

    @staticmethod
    def _row(con, mode):
        return con.execute("SELECT * FROM portfolios WHERE mode=?", (mode,)).fetchone()

    @staticmethod
    def _event(con, mode, event):
        cursor = con.execute("""INSERT INTO transactions
            (mode,occurred_at,action,amount,quantity,price,fees,cash_after,shares_after,realized_pnl,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (mode, str(event.get("Date") or utcnow()), str(event.get("Opération", event.get("Action", "OPERATION"))),
             safe_number(event.get("Montant ($)", event.get("Montant opération ($)"))),
             safe_number(event.get("Quantité XLE")), safe_number(event.get("Prix XLE ($)")),
             safe_number(event.get("Frais ($)")), safe_number(event.get("Cash après ($)")),
             safe_number(event.get("Parts après")), safe_number(event.get("P&L réalisé ($)")),
             json_text(event)))
        return cursor.lastrowid

    @staticmethod
    def _snapshot(con, mode, row, price, date, source, always=False):
        price = safe_number(price)
        if price is not None and price <= 0:
            price = None
        if date is None:
            price = None
        if row["shares"] > 0 and price is None:
            return False  # ne jamais valoriser une position ouverte à un cours inventé
        value = row["cash"] + (row["shares"] * price if price is not None else 0.0)
        day = market_day(date) if price is not None else None
        state = [day, price, *[row[k] for k in FIELDS], value]
        prev = con.execute("SELECT * FROM portfolio_snapshots WHERE mode=? ORDER BY id DESC LIMIT 1",
                           (mode,)).fetchone()
        if prev is not None and not always:
            before = [prev["market_date"], prev["market_price"], *[prev[k] for k in FIELDS],
                      prev["total_value"]]
            if state == before:
                return False
        con.execute("""INSERT INTO portfolio_snapshots
            (mode,recorded_at,market_date,market_price,cash,shares,deposits,cost_basis,
             realized_pnl,total_value,total_pnl,source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (mode, utcnow(), day, price, row["cash"], row["shares"], row["deposits"],
             row["cost_basis"], row["realized_pnl"], value, value-row["deposits"], source))
        return True

    def get_or_create(self, mode, initial=None):
        self.validate_mode(mode)
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if self._row(con, mode) is None:
                initial = initial if initial is not None else empty_portfolio()
                values = self.validate_wallet(initial)
                con.execute("""INSERT INTO portfolios
                    (mode,cash,shares,deposits,cost_basis,realized_pnl,legacy_estimate,revision,updated_at)
                    VALUES (?,?,?,?,?,?,?,0,?)""",
                    (mode, *values, int(bool(initial.get("legacy_estimate"))), utcnow()))
                for item in initial.get("history", []):
                    self._event(con, mode, item)
                self._snapshot(con, mode, self._row(con, mode), None, None, "initialisation")
        return self.load(mode)

    def load(self, mode):
        self.validate_mode(mode)
        with self.connect() as con:
            # Lire portefeuille et journal dans le même snapshot SQLite.
            con.execute("BEGIN")
            row = self._row(con, mode)
            if row is None:
                return None
            result = {k: row[k] for k in FIELDS}
            result.update(version=1, revision=row["revision"],
                          legacy_estimate=bool(row["legacy_estimate"]))
            result["history"] = [json.loads(x[0]) for x in con.execute(
                "SELECT payload_json FROM transactions WHERE mode=? ORDER BY id", (mode,))]
            return result

    def commit(self, mode, expected_revision, updated, events=(), price=None, date=None,
               reset=False, decision_id=None):
        self.validate_mode(mode)
        values = self.validate_wallet(updated)
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = self._row(con, mode)
            if row is None or row["revision"] != expected_revision:
                raise PortfolioConflict("Le portefeuille a été modifié dans une autre session. Actualisez puis réessayez.")
            if decision_id is not None:
                events = list(events)
                if reset or len(events) != 1:
                    raise ValueError("Une décision doit correspondre à une seule transaction.")
                record = self._get_actionable_decision(con, mode, decision_id, expected_revision)
                action = events[0].get("Opération", events[0].get("Action"))
                if action != record["operation"]:
                    raise ValueError("La transaction ne correspond pas à l'opération proposée.")
            if reset:
                # Supprime les réponses liées via ON DELETE CASCADE avant les transactions.
                con.execute("DELETE FROM decision_log WHERE mode=?", (mode,))
                for table in ("transactions", "portfolio_snapshots", "alert_states", "alerts"):
                    con.execute(f"DELETE FROM {table} WHERE mode=?", (mode,))
            con.execute("""UPDATE portfolios SET cash=?,shares=?,deposits=?,cost_basis=?,
                realized_pnl=?,legacy_estimate=?,revision=revision+1,updated_at=? WHERE mode=?""",
                (*values, int(bool(updated.get("legacy_estimate"))), utcnow(), mode))
            for event in events:
                transaction_id = self._event(con, mode, event)
                if decision_id is not None:
                    con.execute("""INSERT INTO decision_responses
                        (decision_id,created_at,response,transaction_id,amount,quantity)
                        VALUES (?,?,?,?,?,?)""",
                        (decision_id, utcnow(), action, transaction_id,
                         safe_number(event.get("Montant ($)", event.get("Montant opération ($)"))),
                         safe_number(event.get("Quantité XLE"))))
            self._snapshot(con, mode, self._row(con, mode), price, date,
                           "réinitialisation" if reset else "opération", always=True)
        return self.load(mode)

    def record_decision(self, mode, expected_revision, decision):
        """Enregistre une observation réelle affichée; déduplique un contexte identique."""
        self.validate_mode(mode)
        status = decision["status"]
        operation = decision.get("operation")
        if status not in ("EN_ATTENTE", "AUCUNE_OPERATION", "NON_EXECUTABLE"):
            raise ValueError("Statut de décision invalide.")
        if operation not in (None, "ACHAT", "VENTE") or (status == "EN_ATTENTE") != (operation is not None):
            raise ValueError("Opération et statut de décision incohérents.")
        prediction = safe_number(decision["prediction_pct"])
        threshold = safe_number(decision["threshold_pct"])
        if prediction is None or threshold is None or threshold < 0:
            raise ValueError("Prévision ou seuil de décision invalide.")
        record = dict(
            forecast_date=str(decision["forecast_date"]),
            market_date=str(decision["market_date"]) if decision.get("market_date") else None,
            wallet_revision=int(expected_revision), model=str(decision["model"]),
            signal=str(decision["signal"]), prediction_pct=round(prediction, 6),
            threshold_pct=round(threshold, 6), regime=str(decision["regime"]),
            operation=operation, status=status, reason=str(decision["reason"]),
        )
        for key, decimals in (("var_pct", 6), ("garch_limit_pct", 6),
                              ("exposure_pct", 6), ("suggested_usd", 2)):
            value = safe_number(decision.get(key))
            record[key] = round(value, decimals) if value is not None else None
        fingerprint = hashlib.sha256(json.dumps(
            record, sort_keys=True, ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")).hexdigest()
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            wallet = self._row(con, mode)
            if wallet is None or wallet["revision"] != expected_revision:
                raise PortfolioConflict("Le portefeuille a changé. Actualisez le signal.")
            con.execute("""INSERT OR IGNORE INTO decision_log
                (mode,fingerprint,created_at,forecast_date,market_date,wallet_revision,
                 model,signal,prediction_pct,threshold_pct,regime,var_pct,garch_limit_pct,
                 exposure_pct,suggested_usd,operation,status,reason)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (mode, fingerprint, utcnow(), record["forecast_date"], record["market_date"],
                 record["wallet_revision"], record["model"], record["signal"],
                 record["prediction_pct"], record["threshold_pct"], record["regime"],
                 record["var_pct"], record["garch_limit_pct"], record["exposure_pct"],
                 record["suggested_usd"], record["operation"], record["status"], record["reason"]))
            row = con.execute("SELECT id FROM decision_log WHERE mode=? AND fingerprint=?",
                              (mode, fingerprint)).fetchone()
            return int(row["id"])

    @staticmethod
    def _get_actionable_decision(con, mode, decision_id, expected_revision):
        row = con.execute("SELECT * FROM decision_log WHERE id=? AND mode=?",
                          (decision_id, mode)).fetchone()
        if row is None or row["wallet_revision"] != expected_revision or row["status"] != "EN_ATTENTE":
            raise ValueError("Décision inexistante, ancienne ou non exécutable.")
        return row

    def refuse_decision(self, mode, decision_id, expected_revision):
        """Refus explicite uniquement; ne modifie ni cash, ni parts, ni révision."""
        self.validate_mode(mode)
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            wallet = self._row(con, mode)
            if wallet is None or wallet["revision"] != expected_revision:
                raise PortfolioConflict("Le portefeuille a changé. Actualisez le signal.")
            self._get_actionable_decision(con, mode, decision_id, expected_revision)
            latest = con.execute("""SELECT response FROM decision_responses
                WHERE decision_id=? ORDER BY id DESC LIMIT 1""", (decision_id,)).fetchone()
            if latest is not None and latest["response"] == "REFUS":
                return False
            con.execute("""INSERT INTO decision_responses(decision_id,created_at,response)
                VALUES (?,?,?)""", (decision_id, utcnow(), "REFUS"))
            return True

    def decisions(self, mode, limit=1000):
        self.validate_mode(mode)
        with self.connect() as con:
            return [dict(r) for r in con.execute("""SELECT d.*,
                r.response AS last_response, r.created_at AS response_at,
                r.transaction_id, r.amount AS executed_amount, r.quantity AS executed_quantity,
                (SELECT COUNT(*) FROM decision_responses rr WHERE rr.decision_id=d.id) AS response_count
                FROM decision_log d LEFT JOIN decision_responses r
                ON r.id=(SELECT MAX(rr.id) FROM decision_responses rr WHERE rr.decision_id=d.id)
                WHERE d.mode=? ORDER BY d.id DESC LIMIT ?""", (mode, int(limit)))]

    def decision_responses(self, mode, limit=1000):
        self.validate_mode(mode)
        with self.connect() as con:
            return [dict(r) for r in con.execute("""SELECT r.*,d.signal,d.operation,d.model
                FROM decision_responses r JOIN decision_log d ON d.id=r.decision_id
                WHERE d.mode=? ORDER BY r.id DESC LIMIT ?""", (mode, int(limit)))]

    def record_market(self, mode, price, date):
        self.validate_mode(mode)
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = self._row(con, mode)
            if row is None:
                return False
            if safe_number(price) is None or date is None:
                return False
            return self._snapshot(con, mode, row, price, date, "cotation")

    def snapshots(self, mode):
        self.validate_mode(mode)
        with self.connect() as con:
            return [dict(row) for row in con.execute(
                "SELECT * FROM portfolio_snapshots WHERE mode=? ORDER BY id", (mode,))]

    def get_preferences(self, mode):
        with self.connect() as con:
            row = con.execute("SELECT payload_json FROM preferences WHERE mode=?", (mode,)).fetchone()
            return json.loads(row[0]) if row else {}

    def set_preferences(self, mode, prefs):
        self.validate_mode(mode)
        payload = json_text(prefs)
        with self.connect() as con:
            con.execute("""INSERT INTO preferences(mode,payload_json) VALUES (?,?)
                ON CONFLICT(mode) DO UPDATE SET payload_json=excluded.payload_json""", (mode,payload))

    def get_alert_settings(self, mode):
        self.validate_mode(mode)
        with self.connect() as con:
            row = con.execute("SELECT settings_json FROM alert_settings WHERE mode=?", (mode,)).fetchone()
            return {**ALERT_DEFAULTS, **(json.loads(row[0]) if row else {})}

    def set_alert_settings(self, mode, settings):
        self.validate_mode(mode)
        settings = {key: settings.get(key, default) for key, default in ALERT_DEFAULTS.items()}
        for key in ("gain_pct", "loss_pct", "risk_pct"):
            v = safe_number(settings[key])
            if v is None or v <= 0:
                raise ValueError("Les seuils d'alerte doivent être strictement positifs.")
            settings[key] = v
        for key in settings:
            if key.endswith("_enabled"):
                settings[key] = bool(settings[key])
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            previous = con.execute("SELECT settings_json FROM alert_settings WHERE mode=?", (mode,)).fetchone()
            old = {**ALERT_DEFAULTS, **(json.loads(previous[0]) if previous else {})}
            con.execute("""INSERT INTO alert_settings(mode,settings_json) VALUES (?,?)
                ON CONFLICT(mode) DO UPDATE SET settings_json=excluded.settings_json""", (mode,json_text(settings)))
            for kind in ("signal","gain","loss","risk","turbulent"):
                keys = [f"{kind}_enabled"] + ([f"{kind}_pct"] if kind in ("gain","loss","risk") else [])
                if any(settings[k] != old[k] for k in keys):
                    con.execute("DELETE FROM alert_states WHERE mode=? AND kind=?", (mode,kind))

    def evaluate_alerts(self, mode, signal=None, pnl_pct=None, risk_pct=None, regime=None):
        """Émet à l'entrée d'une condition, pas à chaque rendu; données inconnues ignorées."""
        self.validate_mode(mode)
        created = []
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT settings_json FROM alert_settings WHERE mode=?", (mode,)).fetchone()
            settings = {**ALERT_DEFAULTS, **(json.loads(row[0]) if row else {})}
            states = {r["kind"]: r["state"] for r in con.execute(
                "SELECT kind,state FROM alert_states WHERE mode=?", (mode,))}
            def state(kind, value, message=None):
                old = states.get(kind)
                con.execute("""INSERT INTO alert_states(mode,kind,state) VALUES (?,?,?)
                    ON CONFLICT(mode,kind) DO UPDATE SET state=excluded.state""", (mode,kind,value))
                if message is not None:
                    con.execute("INSERT INTO alerts(mode,created_at,kind,message) VALUES (?,?,?,?)",
                                (mode,utcnow(),kind,message))
                    created.append(message)
            if settings["signal_enabled"] and signal not in (None, "INDISPONIBLE"):
                signal = str(signal)
                old = states.get("signal")
                state("signal", signal, f"Signal modifié : {old} → {signal}." if old is not None and old != signal else None)
            pnl = safe_number(pnl_pct)
            risk = safe_number(risk_pct)
            conditions = [
                ("gain", None if pnl is None else pnl >= settings["gain_pct"],
                 f"Gain latent de {pnl:+.2f} % : seuil personnalisé atteint." if pnl is not None else ""),
                ("loss", None if pnl is None else pnl <= -settings["loss_pct"],
                 f"Perte latente de {pnl:+.2f} % : seuil personnalisé atteint." if pnl is not None else ""),
                ("risk", None if risk is None else risk >= settings["risk_pct"],
                 f"VaR 95 % estimée du portefeuille : {risk:.2f} %, seuil personnalisé atteint." if risk is not None else ""),
                ("turbulent", None if regime is None else str(regime).casefold()=="turbulent",
                 "Le régime de volatilité GARCH est turbulent."),
            ]
            for kind, active, message in conditions:
                if settings[f"{kind}_enabled"] and active is not None:
                    state(kind, "1" if active else "0", message if active and states.get(kind)!="1" else None)
        return created

    def alerts(self, mode, limit=100):
        self.validate_mode(mode)
        with self.connect() as con:
            return [dict(r) for r in con.execute(
                "SELECT * FROM alerts WHERE mode=? ORDER BY id DESC LIMIT ?", (mode,int(limit)))]

    def unread_count(self, mode):
        self.validate_mode(mode)
        with self.connect() as con:
            return con.execute("SELECT COUNT(*) FROM alerts WHERE mode=? AND is_read=0", (mode,)).fetchone()[0]

    def mark_alerts_read(self, mode):
        self.validate_mode(mode)
        with self.connect() as con:
            con.execute("UPDATE alerts SET is_read=1 WHERE mode=?", (mode,))
