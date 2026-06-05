import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from models import MarketRegime, ScanHistoryItem, StockAnalysis


DB_PATH = Path(__file__).with_name("trading_app.db")


def _to_json(model) -> str:
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json()
    return model.json()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                scanned_count INTEGER NOT NULL,
                opportunities_count INTEGER NOT NULL,
                data_date TEXT NOT NULL,
                market_status TEXT,
                market_score INTEGER,
                market_regime_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_opportunities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_run_id INTEGER NOT NULL,
                rank INTEGER NOT NULL,
                bucket TEXT NOT NULL,
                ticker TEXT NOT NULL,
                stock_name TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target_price REAL NOT NULL,
                risk_reward_ratio REAL NOT NULL,
                score INTEGER NOT NULL,
                confidence_level TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(scan_run_id) REFERENCES scan_runs(id)
            )
            """
        )


def save_scan_run(
    *,
    source: str,
    scanned_count: int,
    data_date: str,
    top: Iterable[StockAnalysis],
    others: Iterable[StockAnalysis],
    market_regime: Optional[MarketRegime],
) -> int:
    top_list = list(top)
    other_list = list(others)
    opportunities = top_list + other_list
    regime_json = _to_json(market_regime) if market_regime else None

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_runs (
                created_at, source, scanned_count, opportunities_count, data_date,
                market_status, market_score, market_regime_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(timespec="seconds"),
                source,
                scanned_count,
                len(opportunities),
                data_date,
                market_regime.status if market_regime else None,
                market_regime.score if market_regime else None,
                regime_json,
            ),
        )
        scan_id = int(cursor.lastrowid)

        for bucket, rows in (("top", top_list), ("other", other_list)):
            for index, stock in enumerate(rows, start=1):
                conn.execute(
                    """
                    INSERT INTO scan_opportunities (
                        scan_run_id, rank, bucket, ticker, stock_name, entry_price,
                        stop_loss, target_price, risk_reward_ratio, score,
                        confidence_level, payload_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scan_id,
                        index,
                        bucket,
                        stock.ticker,
                        stock.stock_name,
                        stock.entry_price,
                        stock.stop_loss,
                        stock.target_price,
                        stock.risk_reward_ratio,
                        stock.score,
                        stock.confidence_level,
                        _to_json(stock),
                    ),
                )

    return scan_id


def list_scan_history(limit: int = 20) -> list[ScanHistoryItem]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, source, scanned_count, opportunities_count,
                   data_date, market_status, market_score
            FROM scan_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [ScanHistoryItem(**dict(row)) for row in rows]
