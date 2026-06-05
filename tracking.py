import json
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from models import (
    RecommendationPerformanceItem,
    RecommendationPerformanceResponse,
    StrategyGroupPerformance,
    StrategyPerformanceResponse,
)
from storage import get_connection
from trading_costs import net_result_r


TRACKING_STATUSES = {
    "success": "ناجحة - وصل الهدف",
    "failed": "فاشلة - ضرب الوقف",
    "open": "مفتوحة",
    "not_triggered": "لم يتفعل الدخول",
    "waiting": "بانتظار بيانات لاحقة",
}


def _latest_rows(tickers: Optional[list[str]], scan_id: Optional[int], limit: int) -> list[dict]:
    params = []
    where = []
    if scan_id is not None:
        where.append("r.id = ?")
        params.append(scan_id)
    if tickers:
        placeholders = ",".join("?" for _ in tickers)
        where.append(f"o.ticker IN ({placeholders})")
        params.extend(tickers)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    if scan_id is None:
        query = f"""
        WITH ranked AS (
            SELECT
                r.id AS scan_id, r.created_at, r.data_date,
                o.id AS opportunity_id, o.ticker, o.stock_name, o.entry_price,
                o.stop_loss, o.target_price, o.risk_reward_ratio, o.score, o.payload_json,
                ROW_NUMBER() OVER (PARTITION BY o.ticker ORDER BY r.id DESC, o.rank ASC) AS rn
            FROM scan_opportunities o
            JOIN scan_runs r ON r.id = o.scan_run_id
            {where_sql}
        )
        SELECT * FROM ranked
        WHERE rn = 1
        ORDER BY scan_id DESC
        LIMIT ?
        """
    else:
        query = f"""
        SELECT
            r.id AS scan_id, r.created_at, r.data_date,
            o.id AS opportunity_id, o.ticker, o.stock_name, o.entry_price,
            o.stop_loss, o.target_price, o.risk_reward_ratio, o.score, o.payload_json
        FROM scan_opportunities o
        JOIN scan_runs r ON r.id = o.scan_run_id
        {where_sql}
        ORDER BY o.rank ASC
        LIMIT ?
        """
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def _download_after_signal(ticker: str, signal_date: str) -> pd.DataFrame:
    start = datetime.strptime(signal_date, "%Y-%m-%d") + timedelta(days=1)
    end = datetime.today() + timedelta(days=1)
    data = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="1d",
        progress=False,
        repair=True,
    )
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(subset=["High", "Low", "Close"])


def _round_optional(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _evaluate_row(row: dict, max_hold_days: int) -> RecommendationPerformanceItem:
    ticker = row["ticker"]
    entry = float(row["entry_price"])
    stop = float(row["stop_loss"])
    target = float(row["target_price"])
    risk = entry - stop
    notes = []
    setup_type = "غير محدد"
    try:
        payload = json.loads(row.get("payload_json") or "{}")
        setup_type = payload.get("setup_type") or "غير محدد"
    except json.JSONDecodeError:
        payload = {}
    data = _download_after_signal(ticker, row["data_date"])

    if data.empty:
        return RecommendationPerformanceItem(
            scan_id=row["scan_id"],
            opportunity_id=row["opportunity_id"],
            ticker=ticker,
            stock_name=row["stock_name"],
            setup_type=setup_type,
            signal_date=row["data_date"],
            created_at=row["created_at"],
            entry_price=entry,
            stop_loss=stop,
            target_price=target,
            entry_triggered=False,
            status=TRACKING_STATUSES["waiting"],
            days_elapsed=0,
            notes=["لا توجد بيانات تداول بعد تاريخ الترشيح."],
        )

    entry_triggered = False
    status = TRACKING_STATUSES["not_triggered"]
    exit_price = None
    latest = data.iloc[-1]
    highest = float(data["High"].max())
    lowest = float(data["Low"].min())
    latest_close = float(latest["Close"])

    for _, candle in data.iterrows():
        high = float(candle["High"])
        low = float(candle["Low"])
        if not entry_triggered:
            if high >= entry:
                entry_triggered = True
                status = TRACKING_STATUSES["open"]
            else:
                continue

        # Conservative same-day handling: if target and stop both appear after entry, count stop first.
        if low <= stop:
            status = TRACKING_STATUSES["failed"]
            exit_price = stop
            break
        if high >= target:
            status = TRACKING_STATUSES["success"]
            exit_price = target
            break

    days_elapsed = len(data)
    if entry_triggered and status == TRACKING_STATUSES["open"] and days_elapsed >= max_hold_days:
        status = "مفتوحة - تجاوزت مدة المتابعة"
        notes.append(f"تجاوزت {max_hold_days} جلسات دون هدف أو وقف؛ راجع الخروج الزمني.")

    if not entry_triggered:
        notes.append("لم يصل السعر إلى سعر الدخول بعد الترشيح.")
    elif status == TRACKING_STATUSES["open"]:
        notes.append("الصفقة ما زالت بين الدخول والهدف والوقف.")

    unrealized_return_pct = ((latest_close - entry) / entry) * 100 if entry_triggered else None
    max_favorable_pct = ((highest - entry) / entry) * 100 if entry_triggered else None
    max_adverse_pct = ((lowest - entry) / entry) * 100 if entry_triggered else None
    reference_price = exit_price if exit_price is not None else latest_close
    result_r = net_result_r(entry, reference_price, risk) if entry_triggered and risk > 0 else None

    return RecommendationPerformanceItem(
        scan_id=row["scan_id"],
        opportunity_id=row["opportunity_id"],
        ticker=ticker,
        stock_name=row["stock_name"],
        setup_type=setup_type,
        signal_date=row["data_date"],
        created_at=row["created_at"],
        entry_price=round(entry, 2),
        stop_loss=round(stop, 2),
        target_price=round(target, 2),
        current_price=_round_optional(latest_close),
        latest_price_date=data.index[-1].strftime("%Y-%m-%d"),
        highest_price=_round_optional(highest),
        lowest_price=_round_optional(lowest),
        entry_triggered=entry_triggered,
        status=status,
        days_elapsed=days_elapsed,
        unrealized_return_pct=_round_optional(unrealized_return_pct),
        max_favorable_pct=_round_optional(max_favorable_pct),
        max_adverse_pct=_round_optional(max_adverse_pct),
        result_r=_round_optional(result_r),
        notes=notes,
    )


def _profit_factor(values: list[float]) -> float:
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss == 0:
        return round(gross_profit, 2) if gross_profit else 0
    return round(gross_profit / gross_loss, 2)


def _group_performance(name: str, items: list[RecommendationPerformanceItem]) -> StrategyGroupPerformance:
    closed = [item for item in items if item.status in {TRACKING_STATUSES["success"], TRACKING_STATUSES["failed"]}]
    values = [item.result_r for item in closed if item.result_r is not None]
    successful = sum(1 for item in closed if item.status == TRACKING_STATUSES["success"])
    failed = sum(1 for item in closed if item.status == TRACKING_STATUSES["failed"])
    return StrategyGroupPerformance(
        name=name,
        total=len(items),
        closed=len(closed),
        successful=successful,
        failed=failed,
        win_rate=round((successful / len(closed)) * 100, 2) if closed else 0,
        average_r=round(sum(values) / len(values), 2) if values else 0,
        profit_factor=_profit_factor(values),
        expectancy_r=round(sum(values) / len(values), 2) if values else 0,
    )


def evaluate_recommendations(
    tickers: Optional[list[str]] = None,
    scan_id: Optional[int] = None,
    limit: int = 50,
    max_hold_days: int = 10,
) -> RecommendationPerformanceResponse:
    rows = _latest_rows(tickers=tickers, scan_id=scan_id, limit=limit)
    items = [_evaluate_row(row, max_hold_days=max_hold_days) for row in rows]

    successful = sum(1 for item in items if item.status == TRACKING_STATUSES["success"])
    failed = sum(1 for item in items if item.status == TRACKING_STATUSES["failed"])
    not_triggered = sum(1 for item in items if item.status == TRACKING_STATUSES["not_triggered"])
    open_count = len(items) - successful - failed - not_triggered
    summary = (
        f"تم تقييم {len(items)} ترشيح: {successful} ناجح، {failed} فاشل، "
        f"{open_count} مفتوح/بانتظار، {not_triggered} لم يتفعل."
    )

    return RecommendationPerformanceResponse(
        summary=summary,
        total=len(items),
        successful=successful,
        failed=failed,
        open=open_count,
        not_triggered=not_triggered,
        items=items,
    )


def evaluate_strategy_performance(
    tickers: Optional[list[str]] = None,
    scan_id: Optional[int] = None,
    limit: int = 200,
    max_hold_days: int = 10,
) -> StrategyPerformanceResponse:
    performance = evaluate_recommendations(
        tickers=tickers,
        scan_id=scan_id,
        limit=limit,
        max_hold_days=max_hold_days,
    )
    items = performance.items
    closed = [item for item in items if item.status in {TRACKING_STATUSES["success"], TRACKING_STATUSES["failed"]}]
    values = [item.result_r for item in closed if item.result_r is not None]
    successful = sum(1 for item in closed if item.status == TRACKING_STATUSES["success"])
    failed = sum(1 for item in closed if item.status == TRACKING_STATUSES["failed"])

    groups: dict[str, list[RecommendationPerformanceItem]] = {}
    for item in items:
        groups.setdefault(item.setup_type or "غير محدد", []).append(item)

    best_trades = sorted(
        [item for item in items if item.result_r is not None],
        key=lambda item: item.result_r or 0,
        reverse=True,
    )[:10]
    worst_trades = sorted(
        [item for item in items if item.result_r is not None],
        key=lambda item: item.result_r or 0,
    )[:10]
    win_rate = round((successful / len(closed)) * 100, 2) if closed else 0
    average_r = round(sum(values) / len(values), 2) if values else 0
    summary = (
        f"أداء الاستراتيجية: {len(closed)} صفقات مغلقة من أصل {len(items)} ترشيح، "
        f"نسبة النجاح {win_rate}%، متوسط R = {average_r}."
    )

    return StrategyPerformanceResponse(
        summary=summary,
        total_recommendations=len(items),
        closed_trades=len(closed),
        successful=successful,
        failed=failed,
        open=performance.open,
        not_triggered=performance.not_triggered,
        win_rate=win_rate,
        average_r=average_r,
        profit_factor=_profit_factor(values),
        expectancy_r=average_r,
        best_trades=best_trades,
        worst_trades=worst_trades,
        by_setup_type=[
            _group_performance(name, group_items)
            for name, group_items in sorted(groups.items(), key=lambda pair: len(pair[1]), reverse=True)
        ],
    )
