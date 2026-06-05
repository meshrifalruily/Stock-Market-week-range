import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_prices (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                PRIMARY KEY (ticker, date)
            )
            """
        )


def save_bulk_prices(bulk_data: "pd.DataFrame", tickers: Iterable[str]) -> int:
    """Persist a bulk OHLCV snapshot (MultiIndex columns) for later reuse.

    Upserts by (ticker, date) so re-running a scan refreshes rather than
    duplicates. Returns the number of rows written.
    """
    if bulk_data is None or bulk_data.empty or not isinstance(bulk_data.columns, pd.MultiIndex):
        return 0

    available = set(bulk_data.columns.get_level_values(0))
    rows = []
    for ticker in tickers:
        if ticker not in available:
            continue
        try:
            ticker_df = bulk_data[ticker].dropna(subset=["Close"])
        except (KeyError, ValueError):
            continue
        for index, row in ticker_df.iterrows():
            try:
                rows.append(
                    (
                        ticker,
                        pd.to_datetime(index).strftime("%Y-%m-%d"),
                        float(row["Open"]),
                        float(row["High"]),
                        float(row["Low"]),
                        float(row["Close"]),
                        float(row["Volume"]),
                    )
                )
            except (TypeError, ValueError, KeyError):
                continue

    if not rows:
        return 0
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO daily_prices (ticker, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_bulk_prices(tickers: List[str]) -> "pd.DataFrame":
    """Rebuild a yfinance-style bulk frame (MultiIndex columns) from the cache."""
    if not tickers:
        return pd.DataFrame()

    placeholders = ",".join("?" for _ in tickers)
    with get_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT ticker, date, open, high, low, close, volume
            FROM daily_prices
            WHERE ticker IN ({placeholders})
            ORDER BY date
            """,
            tickers,
        ).fetchall()
    if not rows:
        return pd.DataFrame()

    by_ticker: dict = defaultdict(list)
    for row in rows:
        by_ticker[row["ticker"]].append(row)

    frames = []
    for ticker, ticker_rows in by_ticker.items():
        index = pd.to_datetime([row["date"] for row in ticker_rows])
        frame = pd.DataFrame(
            {
                "Open": [row["open"] for row in ticker_rows],
                "High": [row["high"] for row in ticker_rows],
                "Low": [row["low"] for row in ticker_rows],
                "Close": [row["close"] for row in ticker_rows],
                "Volume": [row["volume"] for row in ticker_rows],
            },
            index=index,
        )
        frame.columns = pd.MultiIndex.from_product([[ticker], frame.columns])
        frames.append(frame)

    return pd.concat(frames, axis=1)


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
