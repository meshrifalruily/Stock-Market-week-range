from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd


RIYADH_TZ = ZoneInfo("Asia/Riyadh")
SAUDI_WEEKEND = {4, 5}  # Friday, Saturday


def today_riyadh() -> date:
    return datetime.now(RIYADH_TZ).date()


def is_saudi_trading_day(day: date) -> bool:
    return day.weekday() not in SAUDI_WEEKEND


def previous_saudi_trading_day(reference_day: date | None = None) -> date:
    current = (reference_day or today_riyadh()) - timedelta(days=1)
    while not is_saudi_trading_day(current):
        current -= timedelta(days=1)
    return current


def filter_to_analysis_date(
    data: pd.DataFrame,
    analysis_date: date | None = None,
    require_exact: bool = False,
) -> pd.DataFrame:
    if data.empty:
        return data

    cutoff = analysis_date or previous_saudi_trading_day()
    index_dates = pd.to_datetime(data.index).date
    mask = [index_date <= cutoff for index_date in index_dates]
    filtered = data.loc[mask]
    if require_exact and cutoff not in set(index_dates):
        return data.iloc[0:0]
    return filtered


def latest_available_date(data: pd.DataFrame) -> date | None:
    if data.empty:
        return None
    return pd.to_datetime(data.index).date.max()
