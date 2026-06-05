import os
import tempfile
from datetime import datetime, timedelta

import yfinance as yf
import pandas as pd

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "tasi_numba_cache"))

import pandas_ta as ta
from market_calendar import filter_to_analysis_date, previous_saudi_trading_day
from typing import List, Optional, Tuple, Dict
from models import BacktestSummary, BacktestTrade, MarketRegime, NextDayTradePlan, StockAnalysis
from trading_costs import gross_result_r, net_result_r
from config import (
    BASE_MIN_SCORE,
    STRONG_MARKET_MIN_SCORE,
    WEAK_MARKET_MIN_SCORE,
    STRONG_MARKET_SCORE,
    WEAK_MARKET_SCORE,
    WEAK_MARKET_MAX_RESULTS,
    RS_LOOKBACK_PERIODS,
    RS_LOOKBACK_WEIGHTS,
    RS_MIN_RATING,
    PRICE_CACHE_ENABLED,
)
from storage import save_bulk_prices, load_bulk_prices

MIN_PRICE = 5
MIN_DAILY_TURNOVER = 5_000_000
MIN_AVG_TURNOVER = 4_000_000
MIN_VOLUME_RATIO = 1.2
MIN_RISK_REWARD = 1.7
MAX_ATR_PCT = 5.5
MAX_ENTRY_RISK_PCT = 5.0
MIN_CLOSE_LOCATION = 0.45

class TasiScanner:
    def __init__(self, tickers: List[str], data_source: str = "auto"):
        self.tickers = tickers
        self.batch_size = 60
        self.data_source = data_source if data_source in {"auto", "yfinance", "investing"} else "auto"
        self.analysis_date = previous_saudi_trading_day()
        self._index_df: Optional[pd.DataFrame] = None
        self.last_scan_stats = {
            "fresh_data_count": 0,
            "stale_data_count": 0,
            "missing_data_count": 0,
            "applied_min_score": BASE_MIN_SCORE,
        }

    @staticmethod
    def _nearest_levels(df: pd.DataFrame, current_price: float) -> Tuple[float, float]:
        """Find practical support/resistance from recent swing range."""
        recent = df.tail(60)
        below_price = recent[recent["Low"] < current_price]["Low"]
        above_price = recent[recent["High"] > current_price]["High"]

        support = float(below_price.max()) if not below_price.empty else float(recent["Low"].min())
        resistance = float(above_price.min()) if not above_price.empty else float(recent["High"].max())
        return round(support, 2), round(resistance, 2)

    @staticmethod
    def _cluster_levels(df: pd.DataFrame, current_price: float, atr: float) -> Tuple[float, float]:
        """Cluster recent swing pivots into touch-weighted support/resistance.

        A level tested several times is stronger than a single passing extreme,
        so we collect local pivots, merge ones within an ATR tolerance, and pick
        the most-touched cluster on each side of price.
        """
        recent = df.tail(120)
        if len(recent) < 20:
            return TasiScanner._nearest_levels(df, current_price)

        highs = recent["High"].values
        lows = recent["Low"].values
        span = 3
        pivots: List[float] = []
        for i in range(span, len(recent) - span):
            if highs[i] == max(highs[i - span:i + span + 1]):
                pivots.append(float(highs[i]))
            if lows[i] == min(lows[i - span:i + span + 1]):
                pivots.append(float(lows[i]))
        if not pivots:
            return TasiScanner._nearest_levels(df, current_price)

        tolerance = max(atr, current_price * 0.01)
        pivots.sort()
        clusters: List[List[float]] = []  # [mean, touch_count, sum]
        for price in pivots:
            if clusters and abs(price - clusters[-1][0]) <= tolerance:
                clusters[-1][2] += price
                clusters[-1][1] += 1
                clusters[-1][0] = clusters[-1][2] / clusters[-1][1]
            else:
                clusters.append([price, 1, price])

        below = [c for c in clusters if c[0] < current_price]
        above = [c for c in clusters if c[0] > current_price]

        def strongest(cands: List[List[float]]) -> Optional[float]:
            if not cands:
                return None
            return max(cands, key=lambda c: (c[1], -abs(c[0] - current_price)))[0]

        support = strongest(below)
        resistance = strongest(above)
        support = support if support is not None else float(recent["Low"].min())
        resistance = resistance if resistance is not None else float(recent["High"].max())
        return round(support, 2), round(resistance, 2)

    @staticmethod
    def _weekly_trend_aligned(df: pd.DataFrame) -> Optional[bool]:
        """Multi-timeframe filter: confirm a rising trend on the weekly chart.

        Resamples daily bars into Saudi trading weeks (ending Thursday) and
        requires price above the 10-week average, that average rising over the
        30-week, and a higher close than four weeks ago.
        """
        if len(df) < 70:
            return None
        weekly = (
            df.resample("W-THU")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna()
        )
        if len(weekly) < 12:
            return None
        w_close = weekly["Close"]
        w_sma10 = ta.sma(w_close, length=10)
        if w_sma10 is None or pd.isna(w_sma10.iloc[-1]):
            return None

        price = float(w_close.iloc[-1])
        aligned = price > float(w_sma10.iloc[-1])
        if len(weekly) >= 30:
            w_sma30 = ta.sma(w_close, length=30)
            if w_sma30 is not None and not pd.isna(w_sma30.iloc[-1]):
                aligned = aligned and float(w_sma10.iloc[-1]) > float(w_sma30.iloc[-1])
        if len(w_close) >= 5:
            aligned = aligned and price >= float(w_close.iloc[-5])
        return bool(aligned)

    @staticmethod
    def _detect_vcp(df: pd.DataFrame) -> bool:
        """Approximate Minervini's Volatility Contraction Pattern.

        Looks for successively tighter price ranges over the last three ~2-week
        windows, a tight final contraction, and volume dry-up versus the prior
        baseline — the classic 'coiling before breakout' footprint.
        """
        if len(df) < 60:
            return False
        recent = df.tail(30)
        window = 10
        ranges: List[float] = []
        for start in range(0, 30, window):
            chunk = recent.iloc[start:start + window]
            if len(chunk) < window:
                continue
            mean_close = float(chunk["Close"].mean())
            if mean_close <= 0:
                return False
            ranges.append((float(chunk["High"].max()) - float(chunk["Low"].min())) / mean_close)
        if len(ranges) < 3:
            return False

        contracting = ranges[0] > ranges[1] > ranges[2]
        tight_final = ranges[2] < 0.08
        last_vol = float(recent["Volume"].tail(10).mean())
        baseline_vol = float(df["Volume"].tail(50).head(40).mean())
        dry_up = baseline_vol > 0 and last_vol < baseline_vol
        return bool(contracting and tight_final and dry_up)

    @staticmethod
    def _volume_signals(df: pd.DataFrame) -> dict:
        """Directional volume: OBV trend, up/down volume ratio, pocket pivot."""
        result = {"obv_trend": None, "up_down_volume_ratio": None, "pocket_pivot": False}
        if len(df) < 30:
            return result

        obv = ta.obv(df["Close"], df["Volume"])
        if obv is not None and len(obv) >= 20:
            obv_sma = ta.sma(obv, length=20)
            if obv_sma is not None and not pd.isna(obv_sma.iloc[-1]):
                if float(obv.iloc[-1]) > float(obv_sma.iloc[-1]):
                    result["obv_trend"] = "صاعد"
                elif float(obv.iloc[-1]) < float(obv_sma.iloc[-1]):
                    result["obv_trend"] = "هابط"
                else:
                    result["obv_trend"] = "محايد"

        recent = df.tail(50)
        change = recent["Close"].diff()
        up_vol = float(recent.loc[change > 0, "Volume"].sum())
        down_vol = float(recent.loc[change < 0, "Volume"].sum())
        if down_vol > 0:
            result["up_down_volume_ratio"] = round(up_vol / down_vol, 2)

        if float(df.iloc[-1]["Close"]) > float(df.iloc[-2]["Close"]):
            prior10 = df.tail(11).iloc[:-1]
            down_days = prior10[prior10["Close"].diff() < 0]
            max_down_vol = float(down_days["Volume"].max()) if not down_days.empty else 0.0
            if max_down_vol > 0 and float(df.iloc[-1]["Volume"]) > max_down_vol:
                result["pocket_pivot"] = True
        return result

    @staticmethod
    def _build_next_day_plan(
        stock_name: str,
        ticker: str,
        entry_price: float,
        stop_loss: float,
        target_price: float,
        support_level: float,
        resistance_level: float,
        atr: float,
        is_bounce_zone: bool,
        is_breakout: bool,
    ) -> NextDayTradePlan:
        gap_up_limit = round(entry_price + (atr * 0.5), 2)
        gap_down_watch = round(max(support_level, stop_loss), 2)

        if is_breakout:
            entry_condition = (
                f"راقب {stock_name}: الدخول يكون فقط إذا حافظ السعر على التداول فوق {resistance_level:.2f} "
                f"أو أعاد اختبارها بدون كسر واضح، مع بقاء السعر فوق {entry_price:.2f}."
            )
        elif is_bounce_zone:
            entry_condition = (
                f"راقب {stock_name}: الدخول يكون عند ثبات السعر فوق الدعم {support_level:.2f} "
                f"ثم تجاوز {entry_price:.2f} بزخم وحجم تداول جيد."
            )
        else:
            entry_condition = (
                f"راقب {stock_name}: الدخول يكون عند تداول مستقر فوق {entry_price:.2f} "
                f"مع عدم الاقتراب من كسر الدعم {support_level:.2f}."
            )

        return NextDayTradePlan(
            watch_stock=f"{stock_name} ({ticker})",
            entry_condition=entry_condition,
            invalidation_condition=(
                f"تلغى الخطة إذا كسر السعر {stop_loss:.2f} أو أغلق بوضوح تحت الدعم {support_level:.2f}. "
                "لا يتم تحويل وقف الخسارة إلى متوسط شراء."
            ),
            target_plan=(
                f"الهدف الفني الأول {target_price:.2f}. إذا وصل السعر قرب الهدف مع ضعف حجم التداول، "
                "يفضل جني ربح جزئي أو رفع الوقف حسب حركة السهم."
            ),
            gap_up_plan=(
                f"إذا افتتح السهم بفجوة صاعدة أعلى من {gap_up_limit:.2f} فلا تطارد السعر عند الافتتاح. "
                f"انتظر تهدئة أو عودة قرب {entry_price:.2f} مع ثبات فوقها قبل التفكير بالدخول."
            ),
            gap_down_plan=(
                f"إذا افتتح بفجوة هابطة لكنه بقي فوق {gap_down_watch:.2f} فانتظر أول 15-30 دقيقة للتأكد من عودة الطلب. "
                f"إذا كسر {stop_loss:.2f} يتم تجاهل الفرصة لذلك اليوم."
            ),
            risk_note=(
                "هذه خطة مراقبة لليوم التالي وليست أمر شراء تلقائي. لا تخاطر بأكثر من نسبة محددة من رأس المال في الصفقة."
            ),
        )

    @staticmethod
    def _to_multiindex_data(ticker: str, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data
        if not isinstance(data.columns, pd.MultiIndex):
            data.columns = pd.MultiIndex.from_product([[ticker], data.columns])
        return data

    def _has_exact_analysis_date(self, data: pd.DataFrame) -> bool:
        if data.empty:
            return False
        latest_date = pd.to_datetime(data.index.max()).date()
        return latest_date == self.analysis_date

    def _fetch_yfinance_data(self) -> pd.DataFrame:
        """Downloads data from Yahoo Finance in batches for reliability."""
        if not self.tickers:
            return pd.DataFrame()

        frames = []
        try:
            for start in range(0, len(self.tickers), self.batch_size):
                batch = self.tickers[start:start + self.batch_size]
                data = yf.download(
                    batch,
                    period="1y",
                    interval="1d",
                    progress=False,
                    group_by="ticker",
                    repair=True,
                )
                if not data.empty:
                    data = filter_to_analysis_date(data, self.analysis_date, require_exact=True)
                    if not isinstance(data.columns, pd.MultiIndex) and len(batch) == 1:
                        data = self._to_multiindex_data(batch[0], data)
                    frames.append(data)

            if not frames:
                return pd.DataFrame()

            return pd.concat(frames, axis=1)
        except Exception as e:
            print(f"Error in bulk download: {e}")
            return pd.DataFrame()

    def _fetch_investing_ticker(self, ticker: str) -> pd.DataFrame:
        """Fetch a single Saudi stock from Investing.com through investpy."""
        try:
            import investpy
        except ImportError:
            return pd.DataFrame()

        symbol = ticker.replace(".SR", "")
        to_date = datetime.today()
        from_date = to_date - timedelta(days=370)

        try:
            data = investpy.get_stock_historical_data(
                stock=symbol,
                country="saudi arabia",
                from_date=from_date.strftime("%d/%m/%Y"),
                to_date=to_date.strftime("%d/%m/%Y"),
                interval="Daily",
            )
        except Exception as exc:
            print(f"Investing.com fetch failed for {ticker}: {exc}")
            return pd.DataFrame()

        if data.empty:
            return pd.DataFrame()

        data = data.rename(columns={"Open": "Open", "High": "High", "Low": "Low", "Close": "Close", "Volume": "Volume"})
        data = filter_to_analysis_date(data, self.analysis_date, require_exact=True)
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(column in data.columns for column in required):
            return pd.DataFrame()

        return self._to_multiindex_data(ticker, data[required])

    def _fetch_investing_data(self, tickers: Optional[List[str]] = None) -> pd.DataFrame:
        """Downloads data from Investing.com one ticker at a time."""
        requested_tickers = tickers or self.tickers
        frames = []

        for ticker in requested_tickers:
            data = self._fetch_investing_ticker(ticker)
            if not data.empty:
                frames.append(data)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, axis=1)

    def fetch_bulk_data(self) -> pd.DataFrame:
        if self.data_source == "investing":
            data = self._fetch_investing_data()
        else:
            data = self._fetch_yfinance_data()
            if self.data_source != "yfinance" and data.empty:
                data = self._fetch_investing_data()

        if not PRICE_CACHE_ENABLED:
            return data

        if not data.empty:
            try:
                save_bulk_prices(data, self.tickers)
            except Exception as exc:
                print(f"Price cache write failed: {exc}")
            return data

        # Live sources returned nothing — fall back to the cached snapshot so a
        # rate-limit blip doesn't kill the whole scan. scan_all still enforces
        # analysis-date freshness, so a stale cache simply yields no signals.
        try:
            cached = load_bulk_prices(self.tickers)
            if not cached.empty:
                print("Live data empty; using cached daily prices as fallback.")
                return cached
        except Exception as exc:
            print(f"Price cache read failed: {exc}")
        return data

    def _flatten_price_data(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = filter_to_analysis_date(data, self.analysis_date, require_exact=True)
        return data.dropna(subset=["Close"])

    def _load_index_data(self) -> pd.DataFrame:
        """Load and cache TASI index data once per scan (reused by regime + RS)."""
        if self._index_df is not None:
            return self._index_df
        try:
            idx = yf.download("^TASI.SR", period="1y", interval="1d", progress=False, repair=True)
            idx = self._flatten_price_data(idx)
        except Exception as exc:
            print(f"Index data load failed: {exc}")
            idx = pd.DataFrame()
        self._index_df = idx
        return idx

    def compute_relative_strength(self, bulk_data: Optional[pd.DataFrame]) -> Dict[str, dict]:
        """IBD-style relative strength vs the index, mapped to a 1-99 percentile.

        Weighted out/under-performance over 3/6/9/12 months, then ranked across
        the whole scanned universe so a high RS means 'stronger than its peers',
        not just 'in an uptrend'. All tickers share Saudi trading days, so
        positional alignment from the latest bar is exact enough.
        """
        index_df = self._load_index_data()
        if (
            index_df.empty
            or bulk_data is None
            or bulk_data.empty
            or not isinstance(bulk_data.columns, pd.MultiIndex)
        ):
            return {}

        index_close = index_df["Close"]
        raw_scores: Dict[str, float] = {}
        for ticker in self.tickers:
            if ticker not in bulk_data.columns.get_level_values(0):
                continue
            ticker_df = bulk_data[ticker].dropna()
            if not self._has_exact_analysis_date(ticker_df):
                continue
            close = ticker_df["Close"]
            if len(close) <= RS_LOOKBACK_PERIODS[0]:
                continue

            weighted = 0.0
            total_weight = 0.0
            for period, weight in zip(RS_LOOKBACK_PERIODS, RS_LOOKBACK_WEIGHTS):
                if len(close) > period and len(index_close) > period:
                    stock_ret = (close.iloc[-1] / close.iloc[-1 - period] - 1) * 100
                    index_ret = (index_close.iloc[-1] / index_close.iloc[-1 - period] - 1) * 100
                    weighted += weight * (stock_ret - index_ret)
                    total_weight += weight
            if total_weight > 0:
                raw_scores[ticker] = weighted / total_weight

        if not raw_scores:
            return {}

        ordered = sorted(raw_scores, key=lambda t: raw_scores[t])
        count = len(ordered)
        ranks: Dict[str, dict] = {}
        for position, ticker in enumerate(ordered):
            percentile = int(round((position / (count - 1)) * 98)) + 1 if count > 1 else 50
            ranks[ticker] = {"rating": percentile, "rs_pct": round(raw_scores[ticker], 2)}
        return ranks

    def _relative_strength_vs_index(self, stock_df: pd.DataFrame) -> Optional[float]:
        """Weighted out/under-performance of one stock vs the index (no percentile).

        Positive means the stock is beating TASI on a blended 3/6/9/12-month
        basis — the single-name version of compute_relative_strength, used by the
        trade evaluator where there's no universe to rank against.
        """
        index_df = self._load_index_data()
        if index_df.empty:
            return None
        close = stock_df["Close"]
        index_close = index_df["Close"]
        if len(close) <= RS_LOOKBACK_PERIODS[0]:
            return None

        weighted = 0.0
        total_weight = 0.0
        for period, weight in zip(RS_LOOKBACK_PERIODS, RS_LOOKBACK_WEIGHTS):
            if len(close) > period and len(index_close) > period:
                stock_ret = (close.iloc[-1] / close.iloc[-1 - period] - 1) * 100
                index_ret = (index_close.iloc[-1] / index_close.iloc[-1 - period] - 1) * 100
                weighted += weight * (stock_ret - index_ret)
                total_weight += weight
        return round(weighted / total_weight, 2) if total_weight > 0 else None

    def _next_earnings_date(self, ticker: str):
        """Best-effort next earnings date via yfinance (formats vary by version).

        Holding a swing trade through an earnings report is the single biggest
        overnight gap risk, so we surface it. Returns a date or None; never raises.
        """
        try:
            handle = yf.Ticker(ticker)
            candidates = []
            calendar = getattr(handle, "calendar", None)
            if isinstance(calendar, dict):
                value = calendar.get("Earnings Date")
                if isinstance(value, (list, tuple)):
                    candidates.extend(value)
                elif value is not None:
                    candidates.append(value)
            elif calendar is not None and hasattr(calendar, "loc"):
                try:
                    row = calendar.loc["Earnings Date"]
                    candidates.extend(list(row.values) if hasattr(row, "values") else [row])
                except Exception:
                    pass

            future = []
            for candidate in candidates:
                try:
                    parsed = pd.to_datetime(candidate).date()
                except (TypeError, ValueError):
                    continue
                if parsed >= self.analysis_date:
                    future.append(parsed)
            return min(future) if future else None
        except Exception as exc:
            print(f"Earnings lookup failed for {ticker}: {exc}")
            return None

    def _flag_earnings_risk(self, stocks: List[StockAnalysis], horizon_days: int = 10) -> None:
        """Annotate candidates whose earnings fall within the trade horizon."""
        for stock in stocks:
            earnings_date = self._next_earnings_date(stock.ticker)
            if earnings_date is None:
                continue
            stock.next_earnings_date = earnings_date.strftime("%Y-%m-%d")
            days_away = (earnings_date - self.analysis_date).days
            if 0 <= days_away <= horizon_days:
                stock.earnings_in_horizon = True
                stock.quality_warnings.append(
                    f"تحذير أرباح: إعلان النتائج متوقع خلال {days_away} يوم ({stock.next_earnings_date}). "
                    "فجوة الأرباح خطر كبير على صفقة سوينغ؛ قلّل الحجم أو تجنّب الاحتفاظ عبر الإعلان."
                )
            else:
                stock.earnings_in_horizon = False

    def assess_market_regime(self, bulk_data: Optional[pd.DataFrame] = None) -> MarketRegime:
        reasons = []
        score = 0
        data_date = "غير متوفر"
        tasi_close = None
        tasi_sma50 = None
        tasi_sma200 = None

        try:
            tasi_df = self._load_index_data()
            if not tasi_df.empty and len(tasi_df) >= 200:
                last = tasi_df.iloc[-1]
                data_date = self.analysis_date.strftime("%Y-%m-%d")
                tasi_close = round(float(last["Close"]), 2)
                tasi_sma50 = round(float(ta.sma(tasi_df["Close"], length=50).iloc[-1]), 2)
                tasi_sma200 = round(float(ta.sma(tasi_df["Close"], length=200).iloc[-1]), 2)

                if tasi_close > tasi_sma50:
                    score += 25
                    reasons.append("المؤشر العام فوق متوسط 50 يوم.")
                else:
                    reasons.append("المؤشر العام تحت متوسط 50 يوم.")

                if tasi_close > tasi_sma200:
                    score += 25
                    reasons.append("المؤشر العام فوق متوسط 200 يوم.")
                else:
                    reasons.append("المؤشر العام تحت متوسط 200 يوم.")
            else:
                reasons.append("بيانات المؤشر العام غير كافية لتقييم الاتجاه طويل الأجل.")
        except Exception as exc:
            print(f"Market regime TASI fetch failed: {exc}")
            reasons.append("تعذر جلب بيانات المؤشر العام.")

        breadth_above_sma50_pct = None
        if bulk_data is not None and not bulk_data.empty and isinstance(bulk_data.columns, pd.MultiIndex):
            checked = 0
            above = 0
            for ticker in self.tickers:
                if ticker not in bulk_data.columns.get_level_values(0):
                    continue
                ticker_df = bulk_data[ticker].dropna()
                if not self._has_exact_analysis_date(ticker_df):
                    continue
                if len(ticker_df) < 50:
                    continue
                sma50 = ta.sma(ticker_df["Close"], length=50)
                if sma50 is None or pd.isna(sma50.iloc[-1]):
                    continue
                checked += 1
                if float(ticker_df.iloc[-1]["Close"]) > float(sma50.iloc[-1]):
                    above += 1

            if checked:
                breadth_above_sma50_pct = round((above / checked) * 100, 1)
                if breadth_above_sma50_pct >= 60:
                    score += 30
                    reasons.append(f"اتساع السوق صحي: {breadth_above_sma50_pct}% من الأسهم فوق SMA50.")
                elif breadth_above_sma50_pct >= 45:
                    score += 18
                    reasons.append(f"اتساع السوق متوسط: {breadth_above_sma50_pct}% من الأسهم فوق SMA50.")
                else:
                    score += 5
                    reasons.append(f"اتساع السوق ضعيف: {breadth_above_sma50_pct}% من الأسهم فوق SMA50.")
        else:
            reasons.append("لم تتوفر بيانات كافية لحساب اتساع السوق.")

        if score >= 70:
            status = "قوي"
            recommendation = "بيئة مناسبة للمضاربة المنضبطة مع السماح بتعرض أعلى تدريجياً."
        elif score >= 45:
            status = "متوسط"
            recommendation = "بيئة انتقائية: قلل عدد الصفقات ولا تدخل إلا في الإعدادات الأعلى جودة."
        else:
            status = "ضعيف"
            recommendation = "الأولوية للمراقبة وحماية رأس المال، وخفض حجم الصفقات إن وجدت."

        return MarketRegime(
            status=status,
            score=min(score, 100),
            data_date=data_date,
            tasi_close=tasi_close,
            tasi_sma50=tasi_sma50,
            tasi_sma200=tasi_sma200,
            breadth_above_sma50_pct=breadth_above_sma50_pct,
            recommendation=recommendation,
            reasons=reasons,
        )

    @staticmethod
    def min_score_for_regime(market_regime: Optional[MarketRegime]) -> int:
        """Raise the quality bar in weak markets, ease it slightly in strong ones."""
        if market_regime is None:
            return BASE_MIN_SCORE
        if market_regime.score >= STRONG_MARKET_SCORE:
            return STRONG_MARKET_MIN_SCORE
        if market_regime.score < WEAK_MARKET_SCORE:
            return WEAK_MARKET_MIN_SCORE
        return BASE_MIN_SCORE

    def analyze_ticker_data(
        self,
        ticker: str,
        ticker_df: pd.DataFrame,
        min_score: int = BASE_MIN_SCORE,
        rs_info: Optional[dict] = None,
    ) -> Optional[StockAnalysis]:
        """Analyzes a single ticker's dataframe."""
        if ticker_df.empty or len(ticker_df) < 50:
            return None

        rs_rating = rs_info.get("rating") if rs_info else None
        relative_strength_pct = rs_info.get("rs_pct") if rs_info else None

        # Clean up column names if they are MultiIndex
        if isinstance(ticker_df.columns, pd.MultiIndex):
            ticker_df.columns = ticker_df.columns.get_level_values(0)

        # Calculate Technical Indicators
        df = ticker_df.copy()
        df["SMA20"] = ta.sma(df["Close"], length=20)
        df["SMA50"] = ta.sma(df["Close"], length=50)
        df["SMA150"] = ta.sma(df["Close"], length=150)
        df["SMA200"] = ta.sma(df["Close"], length=200)
        df["RSI"] = ta.rsi(df["Close"], length=14)
        df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        
        macd_df = ta.macd(df["Close"])
        if macd_df is not None:
            df = pd.concat([df, macd_df], axis=1)
        
        df["VolAvg20"] = ta.sma(df["Volume"], length=20)
        
        # Get latest data points
        last = df.iloc[-1]
        # Check if indicators were calculated successfully
        required_cols = ["SMA20", "SMA50", "SMA150", "SMA200", "RSI", "ATR", "MACD_12_26_9", "MACDs_12_26_9", "VolAvg20"]
        if not all(col in df.columns for col in required_cols):
            return None

        try:
            current_price = float(last["Close"])
            sma20 = float(last["SMA20"])
            sma50 = float(last["SMA50"])
            sma150 = float(last["SMA150"])
            sma200 = float(last["SMA200"])
            rsi = float(last["RSI"])
            volume = float(last["Volume"])
            vol_avg20 = float(last["VolAvg20"])
            macd = float(last["MACD_12_26_9"])
            macd_signal = float(last["MACDs_12_26_9"])
            atr = float(last["ATR"])
        except (TypeError, ValueError):
            return None

        if any(pd.isna(value) for value in [current_price, sma20, sma50, sma150, sma200, rsi, volume, vol_avg20, macd, macd_signal, atr]):
            return None

        if current_price < MIN_PRICE:
            return None

        # --- APPLY GEMINI.MD STRATEGY FILTERS ---
        
        # 1. Trend Filter: Trend-template style alignment before looking for entries.
        recent_252 = df.tail(252)
        high_52w = float(recent_252["High"].max())
        low_52w = float(recent_252["Low"].min())
        pct_from_52w_high = ((current_price - high_52w) / high_52w) * 100 if high_52w else -100
        pct_above_52w_low = ((current_price - low_52w) / low_52w) * 100 if low_52w else 0
        is_trend_template = (
            current_price > sma50
            and current_price > sma150
            and current_price > sma200
            and sma20 > sma50
            and sma50 > sma150
            and sma150 > sma200
            and pct_from_52w_high >= -30
            and pct_above_52w_low >= 20
        )
        is_uptrend = current_price > sma50 and sma20 > sma50 and current_price > sma200
        if not is_uptrend:
            return None

        # Relative-strength gate: skip the weakest names vs the universe even if
        # their own trend is intact (only enforced when index-based RS exists).
        if rs_rating is not None and rs_rating < RS_MIN_RATING:
            return None

        # 2. Momentum Filter: RSI not overbought (>70)
        if rsi < 38 or rsi > 68:
            return None
        
        # 3. Volume and liquidity filters.
        volume_ratio = volume / vol_avg20 if vol_avg20 else 0
        if volume_ratio < MIN_VOLUME_RATIO:
            return None

        turnover = current_price * volume
        avg_turnover = current_price * vol_avg20
        if turnover < MIN_DAILY_TURNOVER or avg_turnover < MIN_AVG_TURNOVER:
            return None

        atr_pct = (atr / current_price) * 100 if current_price else 0
        if atr_pct > MAX_ATR_PCT:
            return None

        day_range = float(last["High"] - last["Low"])
        close_location = ((current_price - float(last["Low"])) / day_range) if day_range > 0 else 0.5
        if close_location < MIN_CLOSE_LOCATION:
            return None

        support_level, resistance_level = self._cluster_levels(df, current_price, atr)
        near_support_pct = ((current_price - support_level) / current_price) * 100 if current_price else 0
        upside_to_resistance_pct = ((resistance_level - current_price) / current_price) * 100 if current_price else 0
        is_breakout = current_price >= resistance_level * 0.995
        is_bounce_zone = 0 <= near_support_pct <= 3.5
        distance_from_sma20_pct = ((current_price - sma20) / sma20) * 100 if sma20 else 0
        if distance_from_sma20_pct > 10 and not is_breakout:
            return None

        is_continuation = upside_to_resistance_pct >= 4 and is_trend_template and macd > macd_signal and volume_ratio >= 1.5
        if not (is_bounce_zone or is_breakout or is_continuation):
            return None

        # Risk Management
        entry_price = round(current_price, 2)
        atr_stop = entry_price - (atr * 1.2)
        support_stop = support_level * 0.985
        stop_loss = round(max(min(atr_stop, support_stop), entry_price * 0.95), 2)
        if is_breakout:
            target_candidate = max(resistance_level, entry_price + (atr * 2.5))
        elif resistance_level > entry_price:
            target_candidate = resistance_level
        elif is_continuation:
            target_candidate = entry_price + (atr * 2.2)
        else:
            return None
        target_price = round(target_candidate, 2)
        
        risk = entry_price - stop_loss
        reward = target_price - entry_price
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0
        risk_pct = (risk / entry_price) * 100 if entry_price else 0
        if risk <= 0 or risk_pct > MAX_ENTRY_RISK_PCT or rr_ratio < MIN_RISK_REWARD:
            return None

        # Axis 2 signals: higher-timeframe trend, VCP, directional volume.
        weekly_trend_aligned = self._weekly_trend_aligned(df)
        vcp_detected = self._detect_vcp(df)
        vol_signals = self._volume_signals(df)
        obv_trend = vol_signals["obv_trend"]
        up_down_volume_ratio = vol_signals["up_down_volume_ratio"]
        pocket_pivot = vol_signals["pocket_pivot"]

        score = 0
        score += 25
        score += 15 if sma20 > sma50 else 0
        score += 12 if is_trend_template else 4
        score += 15 if 40 <= rsi <= 60 else 8
        score += 15 if macd > macd_signal else 5
        score += 15 if volume_ratio >= 1.5 else 10
        score += 10 if is_bounce_zone or is_breakout else 4
        score += 5 if rr_ratio >= 2 else 3
        score += 3 if close_location >= 0.65 else 0
        # Professional confirmation bonuses (saturate at 100).
        score += 4 if (rs_rating is not None and rs_rating >= 70) else 0
        score += 6 if weekly_trend_aligned else 0
        score += 6 if vcp_detected else 0
        score += 4 if pocket_pivot else 0
        score += 3 if obv_trend == "صاعد" else 0
        score = min(score, 100)
        if score < min_score:
            return None

        reasons = []
        reasons.append(f"اتجاه صاعد: السعر {current_price:.2f} فوق SMA50 ({sma50:.2f}) و SMA200 ({sma200:.2f})")
        strategy_tags = ["اتجاه صاعد", "سيولة مؤكدة"]
        quality_warnings = []
        if is_trend_template:
            reasons.append("قالب اتجاه قوي: المتوسطات 50/150/200 مرتبة إيجابياً والسعر قريب نسبياً من قمته السنوية")
            strategy_tags.append("Trend Template")
        else:
            quality_warnings.append("الاتجاه جيد لكنه لا يطابق قالب الاتجاه الكامل 50/150/200.")
        if 40 <= rsi <= 60:
            reasons.append(f"مؤشر RSI مثالي ({rsi:.1f}): زخم في منطقة صحية")
        if macd > macd_signal:
            reasons.append("تقاطع إيجابي لمؤشر MACD")
        if is_bounce_zone:
            reasons.append(f"السعر قريب من دعم حديث عند {support_level:.2f}")
            setup_type = "Pullback Bounce"
            strategy_tags.append("Pullback")
        elif is_breakout:
            reasons.append(f"اختراق/اقتراب من مقاومة حديثة عند {resistance_level:.2f}")
            setup_type = "Breakout"
            strategy_tags.append("Breakout")
        elif is_continuation:
            reasons.append(f"مساحة صعود قبل المقاومة القريبة: {upside_to_resistance_pct:.1f}%")
            setup_type = "Trend Continuation"
            strategy_tags.append("Continuation")
        else:
            setup_type = "Trend Continuation"
        reasons.append(f"تأكيد السيولة: الحجم {volume:,.0f} يعادل {volume_ratio:.2f}x متوسط 20 يوم")
        reasons.append(f"العائد إلى المخاطرة حقيقي من الهدف الفني: {rr_ratio:.2f} بدون رفع هدف اصطناعي")

        # Axis 2 reasons and tags.
        if rs_rating is not None:
            reasons.append(
                f"قوة نسبية RS={rs_rating}/99 مقابل المؤشر (أداء نسبي مرجّح {relative_strength_pct:+.1f}%)"
            )
            if rs_rating >= 80:
                strategy_tags.append("RS قائد")
            elif rs_rating >= 60:
                strategy_tags.append("RS قوي")
        if weekly_trend_aligned:
            reasons.append("تأكيد الإطار الأسبوعي: الاتجاه صاعد على الفريم الأكبر")
            strategy_tags.append("MTF أسبوعي")
        elif weekly_trend_aligned is False:
            quality_warnings.append("الإطار الأسبوعي لم يؤكد الاتجاه بعد؛ الزخم قد يكون يومياً فقط.")
        if vcp_detected:
            reasons.append("نمط VCP: تضيّق المدى مع جفاف الحجم قبل الحركة المتوقعة")
            strategy_tags.append("VCP")
        if pocket_pivot:
            reasons.append("Pocket Pivot: قفزة حجم شرائية تفوق أكبر يوم بيعي في آخر 10 جلسات")
            strategy_tags.append("Pocket Pivot")
        if obv_trend == "صاعد":
            ratio_text = f" ونسبة حجم صاعد/هابط {up_down_volume_ratio}" if up_down_volume_ratio else ""
            reasons.append(f"تراكم على OBV: الاتجاه صاعد{ratio_text}")
        elif obv_trend == "هابط":
            quality_warnings.append("مؤشر OBV يميل للتوزيع رغم صعود السعر؛ راقب تأكيد الحجم.")

        confidence = "عالية" if score >= 80 else "متوسطة"

        # Axis 3: trade-management plan — trailing stop + scaling out. Raises real
        # expectancy more than any entry filter: lock partial profit, move to
        # breakeven, then trail the rest.
        r_distance = entry_price - stop_loss
        first_scale = round(entry_price + 1.5 * r_distance, 2)
        trail_method = (
            f"وقف متحرك (Chandelier): ثبّت الوقف عند أعلى قمة محققة ناقص 3×ATR ({atr:.2f})، "
            "أو أسفل SMA20 على أساس الإغلاق — أيهما يحمي الربح أكثر مع بقاء الاتجاه."
        )
        scale_out_plan = [
            f"بِع ثلث المركز عند {first_scale} (1.5R) لتأمين جزء من الربح مبكراً.",
            "بعد تحقق 1.5R انقل وقف الباقي إلى نقطة الدخول (تعادل) لإلغاء مخاطرة رأس المال.",
            f"تابِع الباقي بوقف متحرك نحو الهدف {target_price}، واخرج عند كسر بنية الاتجاه أو ضعف الزخم.",
        ]

        # Map to Arabic name
        from tickers import get_stock_display_name
        stock_name = get_stock_display_name(ticker)
        next_day_plan = self._build_next_day_plan(
            stock_name=stock_name,
            ticker=ticker,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            support_level=support_level,
            resistance_level=resistance_level,
            atr=atr,
            is_bounce_zone=is_bounce_zone,
            is_breakout=is_breakout,
        )

        return StockAnalysis(
            stock_name=stock_name,
            ticker=ticker,
            trend_status="صاعد",
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            risk_reward_ratio=rr_ratio,
            score=score,
            support_level=support_level,
            resistance_level=resistance_level,
            atr=round(atr, 2),
            next_day_plan=next_day_plan,
            key_reasons=reasons,
            confidence_level=confidence,
            setup_type=setup_type,
            strategy_tags=strategy_tags,
            quality_warnings=quality_warnings,
            rs_rating=rs_rating,
            relative_strength_pct=relative_strength_pct,
            weekly_trend_aligned=weekly_trend_aligned,
            vcp_detected=vcp_detected,
            pocket_pivot=pocket_pivot,
            obv_trend=obv_trend,
            up_down_volume_ratio=up_down_volume_ratio,
            trail_method=trail_method,
            scale_out_plan=scale_out_plan,
        )

    def evaluate_trade_setup(self, ticker: str, entry: float, sl: float, target: float) -> Optional[Dict]:
        """Critically evaluate a user's trade setup with the same engine as the
        scanner: full trend, relative strength, multi-timeframe, directional
        volume, clustered levels, net-of-cost R/R, market regime, and earnings.

        Separates 'setup quality' (the stock as an opportunity) from 'price
        quality' (the entry/stop/target the user typed), so an unrealistic entry
        can't hide behind a good chart. Any hard problem becomes a blocker that
        caps the score and forces a NO.
        """
        from models import EvaluationStep
        from tickers import TASI_TICKERS_MAP, get_stock_display_name

        steps = []
        blockers = []

        # --- Fetch stock data ---
        try:
            df = yf.download(ticker, period="1y", interval="1d", progress=False, repair=True)
        except Exception as exc:
            print(f"Evaluate fetch failed for {ticker}: {exc}")
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = filter_to_analysis_date(df, self.analysis_date, require_exact=True)
        df = df.dropna(subset=["Close"])
        if df.empty or len(df) < 50:
            return None

        # --- Indicators (mirror analyze_ticker_data) ---
        df["SMA20"] = ta.sma(df["Close"], length=20)
        df["SMA50"] = ta.sma(df["Close"], length=50)
        df["SMA150"] = ta.sma(df["Close"], length=150)
        df["SMA200"] = ta.sma(df["Close"], length=200)
        df["RSI"] = ta.rsi(df["Close"], length=14)
        df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        macd_df = ta.macd(df["Close"])
        if macd_df is not None:
            df = pd.concat([df, macd_df], axis=1)
        df["VolAvg20"] = ta.sma(df["Volume"], length=20)

        last = df.iloc[-1]

        def _f(col):
            try:
                return float(last[col])
            except (TypeError, ValueError, KeyError):
                return float("nan")

        price = _f("Close")
        sma20, sma50, sma150, sma200 = _f("SMA20"), _f("SMA50"), _f("SMA150"), _f("SMA200")
        rsi = _f("RSI")
        atr = _f("ATR")
        macd = _f("MACD_12_26_9")
        macd_signal = _f("MACDs_12_26_9")
        volume = _f("Volume")
        vol_avg20 = _f("VolAvg20")
        if any(pd.isna(v) for v in [price, sma20, sma50, sma200, rsi, atr]):
            return None

        stock_name = get_stock_display_name(ticker)

        # --- Derived signals (reuse engine helpers) ---
        rs_pct = self._relative_strength_vs_index(df)
        support, resistance = self._cluster_levels(df, price, atr if not pd.isna(atr) else price * 0.02)
        weekly_aligned = self._weekly_trend_aligned(df)
        vcp = self._detect_vcp(df)
        vol_sig = self._volume_signals(df)
        obv_trend = vol_sig["obv_trend"]
        volume_ratio = (volume / vol_avg20) if vol_avg20 and not pd.isna(vol_avg20) else 0

        is_full_uptrend = (
            price > sma50 and price > sma200 and sma20 > sma50
            and not pd.isna(sma150) and sma50 > sma150 and sma150 > sma200
        )
        is_basic_uptrend = price > sma50 and sma20 > sma50 and price > sma200

        # ===== STEP 1: Market context (direct TASI trend) =====
        index_df = self._load_index_data()
        market_status_text = "Neutral"
        market_bearish = False
        if not index_df.empty and len(index_df) >= 200:
            tasi_close = float(index_df["Close"].iloc[-1])
            tasi_sma50 = float(ta.sma(index_df["Close"], length=50).iloc[-1])
            tasi_sma200 = float(ta.sma(index_df["Close"], length=200).iloc[-1])
            above50, above200 = tasi_close > tasi_sma50, tasi_close > tasi_sma200
            if above50 and above200:
                label, market_status_text = "صاعد", "Positive"
            elif above50 or above200:
                label, market_status_text = "متذبذب", "Neutral"
            else:
                label, market_status_text, market_bearish = "هابط", "Negative", True
            market_content = (
                f"المؤشر {tasi_close:.0f} مقابل SMA50 ({tasi_sma50:.0f}) وSMA200 ({tasi_sma200:.0f}) — مسار {label}."
            )
        else:
            market_content = "تعذر تقييم اتجاه المؤشر العام حالياً."
        steps.append(EvaluationStep(title="1. سياق السوق (TASI)", content=market_content, status=market_status_text))
        if market_bearish:
            blockers.append("المؤشر العام هابط (تحت 50 و200)؛ بيئة معاكسة للمضاربة الصاعدة.")

        # ===== STEP 2: Trend + relative strength =====
        if is_full_uptrend:
            trend_text, trend_status = "اتجاه صاعد كامل: المتوسطات 20/50/150/200 مرتبة إيجابياً.", "Positive"
        elif is_basic_uptrend:
            trend_text, trend_status = "اتجاه صاعد أساسي: السعر فوق 50 و200 لكن البنية غير مكتملة.", "Neutral"
        else:
            trend_text, trend_status = "السهم ليس في اتجاه صاعد (السعر تحت متوسطات رئيسية).", "Negative"
            blockers.append("الاتجاه ليس صاعداً؛ المضاربة الصاعدة ضد الاتجاه مخاطرة عالية.")
        if rs_pct is not None:
            trend_text += f"\nالقوة النسبية مقابل المؤشر: {rs_pct:+.1f}% ({'يتفوّق' if rs_pct > 0 else 'أضعف من السوق'})."
            if rs_pct < 0 and trend_status == "Positive":
                trend_status = "Neutral"
        steps.append(EvaluationStep(title="2. الاتجاه والقوة النسبية", content=trend_text, status=trend_status))

        # ===== STEP 3: Momentum + volume =====
        momentum_points, momentum_score = [], 0
        if 40 <= rsi <= 65:
            momentum_points.append(f"RSI صحي ({rsi:.0f}).")
            momentum_score += 1
        elif rsi > 70:
            momentum_points.append(f"RSI متضخم ({rsi:.0f}) — مخاطرة ارتداد.")
        else:
            momentum_points.append(f"RSI = {rsi:.0f}.")
        if not pd.isna(macd) and not pd.isna(macd_signal):
            if macd > macd_signal:
                momentum_points.append("MACD فوق خط الإشارة (زخم إيجابي).")
                momentum_score += 1
            else:
                momentum_points.append("MACD تحت خط الإشارة (زخم ضعيف).")
        if volume_ratio >= 1.2:
            momentum_points.append(f"حجم اليوم {volume_ratio:.1f}× المتوسط.")
            momentum_score += 1
        if obv_trend:
            momentum_points.append(f"اتجاه OBV: {obv_trend}.")
            if obv_trend == "صاعد":
                momentum_score += 1
        if weekly_aligned:
            momentum_points.append("الإطار الأسبوعي يؤكد الاتجاه.")
            momentum_score += 1
        if vcp:
            momentum_points.append("نمط انكماش تذبذب (VCP) حاضر.")
        steps.append(EvaluationStep(
            title="3. الزخم والحجم",
            content="\n".join(momentum_points),
            status="Positive" if momentum_score >= 3 else ("Neutral" if momentum_score >= 1 else "Negative"),
        ))

        # ===== STEP 4: Entry reality vs market (the critical gate) =====
        entry_deviation_pct = round(((entry - price) / price) * 100, 2) if price else 0
        if abs(entry_deviation_pct) <= 2:
            entry_text = f"سعر دخولك {entry} قريب من السوق {price:.2f} (فرق {entry_deviation_pct:+.1f}%) — واقعي."
            entry_status = "Positive"
        elif abs(entry_deviation_pct) <= 5:
            entry_text = f"سعر دخولك {entry} يبعد {entry_deviation_pct:+.1f}% عن السوق {price:.2f} — مقبول بحذر."
            entry_status = "Neutral"
        else:
            direction = "أعلى" if entry_deviation_pct > 0 else "أدنى"
            entry_text = (
                f"⚠️ سعر دخولك {entry} {direction} من السوق {price:.2f} بنسبة {abs(entry_deviation_pct):.1f}%. "
                "دخول غير واقعي — تحقّق من الرقم أو لا تطارد السعر."
            )
            entry_status = "Negative"
            blockers.append(f"سعر الدخول يبعد {abs(entry_deviation_pct):.0f}% عن السوق الحالي؛ غير قابل للتنفيذ عملياً.")
        steps.append(EvaluationStep(title="4. واقعية سعر الدخول", content=entry_text, status=entry_status))

        # ===== STEP 5: Stop / target sanity =====
        risk = entry - sl
        reward = target - entry
        risk_pct = (risk / entry) * 100 if entry else 0
        sanity_points, sanity_status = [], "Positive"
        if risk <= 0:
            sanity_points.append("وقف الخسارة عند/فوق الدخول — غير صالح.")
            sanity_status = "Negative"
            blockers.append("وقف الخسارة لا يحمي رأس المال (عند أو فوق الدخول).")
        else:
            if risk_pct > 8:
                sanity_points.append(f"مسافة الوقف واسعة جداً ({risk_pct:.1f}%) — خسارة محتملة كبيرة.")
                sanity_status = "Negative"
                blockers.append(f"المخاطرة لكل سهم {risk_pct:.0f}% أوسع من الحد المنطقي (~8%).")
            elif risk_pct < 1.5:
                sanity_points.append(f"مسافة الوقف ضيقة ({risk_pct:.1f}%) — خطر الخروج المبكر بالضجيج.")
                sanity_status = "Neutral"
            else:
                sanity_points.append(f"مسافة الوقف منطقية ({risk_pct:.1f}%).")
        if risk > 0 and support * 0.99 <= sl <= support * 1.02:
            sanity_points.append(f"الوقف قرب دعم فعلي ({support}).")
        elif risk > 0 and sl > support:
            sanity_points.append(f"الوقف ({sl}) أعلى من الدعم ({support}) — قد يُضرب قبل اختبار الدعم.")
        if target > resistance:
            sanity_points.append(f"الهدف ({target}) فوق المقاومة ({resistance}) — يتطلب اختراقاً مؤكداً.")
            if sanity_status == "Positive":
                sanity_status = "Neutral"
        else:
            sanity_points.append(f"الهدف ({target}) دون المقاومة ({resistance}) — واقعي.")
        steps.append(EvaluationStep(title="5. منطقية الوقف والهدف", content="\n".join(sanity_points), status=sanity_status))

        # ===== STEP 6: Net-of-cost reward/risk =====
        gross_rr = round(reward / risk, 2) if risk > 0 else 0
        net_rr = round(net_result_r(entry, target, risk), 2) if risk > 0 else 0
        if risk > 0:
            rr_text = f"العائد/المخاطرة الإجمالي {gross_rr}، والصافي بعد العمولة والانزلاق {net_rr}."
            if net_rr >= MIN_RISK_REWARD:
                rr_status = "Positive"
            else:
                rr_status = "Negative"
                rr_text += f" أقل من الحد المقبول ({MIN_RISK_REWARD})."
                blockers.append(f"العائد/المخاطرة الصافي {net_rr} دون الحد المقبول {MIN_RISK_REWARD}.")
        else:
            rr_text, rr_status = "لا يمكن حساب العائد/المخاطرة لأن الوقف غير صالح.", "Negative"
        steps.append(EvaluationStep(title="6. العائد/المخاطرة الصافي", content=rr_text, status=rr_status))

        # ===== STEP 7: Earnings risk =====
        earnings_date = self._next_earnings_date(ticker)
        if earnings_date is not None:
            days_away = (earnings_date - self.analysis_date).days
            if 0 <= days_away <= 10:
                steps.append(EvaluationStep(
                    title="7. مخاطر الأرباح",
                    content=f"⚠️ إعلان النتائج خلال {days_away} يوم ({earnings_date.strftime('%Y-%m-%d')}). فجوة الأرباح خطر كبير على صفقة سوينغ.",
                    status="Negative",
                ))
                blockers.append("إعلان أرباح ضمن أفق الصفقة؛ خطر فجوة عالية.")
            else:
                steps.append(EvaluationStep(
                    title="7. مخاطر الأرباح",
                    content=f"أقرب إعلان أرباح {earnings_date.strftime('%Y-%m-%d')} (خارج أفق الصفقة).",
                    status="Positive",
                ))

        # ===== Scoring: setup_quality (stock) vs price_quality (user inputs) =====
        setup_quality = 0
        setup_quality += 35 if is_full_uptrend else (18 if is_basic_uptrend else 0)
        setup_quality += 18 if (rs_pct is not None and rs_pct > 0) else (6 if rs_pct is not None else 0)
        setup_quality += 12 if 40 <= rsi <= 65 else 4
        setup_quality += 10 if (not pd.isna(macd) and not pd.isna(macd_signal) and macd > macd_signal) else 0
        setup_quality += 10 if (volume_ratio >= 1.2 or obv_trend == "صاعد") else 0
        setup_quality += 10 if weekly_aligned else 0
        setup_quality += 5 if vcp else 0
        setup_quality = min(setup_quality, 100)

        price_quality = 0
        if abs(entry_deviation_pct) <= 2:
            price_quality += 35
        elif abs(entry_deviation_pct) <= 5:
            price_quality += 18
        if risk > 0:
            if 1.5 <= risk_pct <= 5:
                price_quality += 20
            elif risk_pct < 1.5:
                price_quality += 12
            elif risk_pct <= 8:
                price_quality += 8
        if net_rr >= 2:
            price_quality += 25
        elif net_rr >= MIN_RISK_REWARD:
            price_quality += 18
        if risk > 0 and sl <= support * 1.02:
            price_quality += 10
        if target <= resistance * 1.005:
            price_quality += 10
        price_quality = min(price_quality, 100)

        overall = (setup_quality + price_quality) / 2
        final_score = max(1, min(10, round(overall / 10)))
        if blockers:
            final_score = min(final_score, 3)
        recommendation = "نعم (YES)" if (final_score >= 7 and not blockers) else "لا (NO)"

        steps.append(EvaluationStep(
            title="8. درجة جودة الصفقة",
            content=(
                f"جودة الإعداد (السهم): {setup_quality}/100 — جودة الأسعار المُدخلة: {price_quality}/100.\n"
                f"الدرجة النهائية: {final_score}/10. التوصية: {recommendation}."
            ),
            status="Positive" if recommendation.startswith("نعم") else "Negative",
        ))

        # ===== STEP 9: Suggestions =====
        suggestions = list(blockers)
        if not is_full_uptrend and is_basic_uptrend:
            suggestions.append("انتظر اكتمال بنية الاتجاه (50>150>200) لإشارة أقوى.")
        if rs_pct is not None and rs_pct < 0:
            suggestions.append("اختر أسهماً تتفوّق على المؤشر (قوة نسبية موجبة).")
        if risk > 0 and net_rr < 2 and abs(entry_deviation_pct) <= 5:
            suggestions.append("حسّن العائد/المخاطرة: قرّب الوقف لدعم أقرب أو ارفع الهدف لمقاومة منطقية.")
        if not suggestions:
            suggestions.append("الصفقة متّسقة فنياً وسعرياً ضمن الحدود.")
        steps.append(EvaluationStep(
            title="9. مقترحات التحسين",
            content="\n".join(dict.fromkeys(suggestions)),
            status="Neutral",
        ))

        summary = (
            f"جودة الإعداد {setup_quality}/100 وجودة الأسعار {price_quality}/100 ← {final_score}/10. "
            + ("الصفقة قابلة للتنفيذ ضمن الخطة." if recommendation.startswith("نعم") else "يوجد ما يمنع الدخول؛ راجع المقترحات.")
        )

        return {
            "stock_name": stock_name,
            "ticker": ticker,
            "current_price": round(float(price), 2),
            "score": final_score,
            "recommendation": recommendation,
            "steps": steps,
            "summary": summary,
            "setup_quality": setup_quality,
            "price_quality": price_quality,
            "entry_deviation_pct": entry_deviation_pct,
            "net_risk_reward": net_rr,
            "blockers": blockers,
        }

    def backtest_ticker(self, ticker: str, max_hold_days: int = 10) -> BacktestSummary:
        data = yf.download(ticker, period="2y", interval="1d", progress=False, repair=True)
        data = self._flatten_price_data(data)
        trades = []

        if data.empty or len(data) < 90:
            return BacktestSummary(
                ticker=ticker,
                trades=0,
                win_rate=0,
                average_r=0,
                expectancy_r=0,
                profit_factor=0,
                max_drawdown_r=0,
                sample=[],
            )

        for signal_index in range(70, len(data) - 2):
            history = data.iloc[: signal_index + 1].copy()
            setup = self.analyze_ticker_data(ticker, history)
            if not setup:
                continue

            entry_index = signal_index + 1
            entry_row = data.iloc[entry_index]
            entry_price = round(float(entry_row["Open"] if not pd.isna(entry_row["Open"]) else entry_row["Close"]), 2)
            stop_loss = setup.stop_loss
            target_price = setup.target_price
            initial_risk = entry_price - stop_loss
            if initial_risk <= 0:
                continue

            exit_price = float(data.iloc[min(entry_index + max_hold_days, len(data) - 1)]["Close"])
            exit_date = data.index[min(entry_index + max_hold_days, len(data) - 1)].strftime("%Y-%m-%d")
            outcome = "زمني"

            for trade_index in range(entry_index, min(entry_index + max_hold_days + 1, len(data))):
                row = data.iloc[trade_index]
                low = float(row["Low"])
                high = float(row["High"])
                row_date = data.index[trade_index].strftime("%Y-%m-%d")

                if low <= stop_loss:
                    exit_price = stop_loss
                    exit_date = row_date
                    outcome = "وقف"
                    break
                if high >= target_price:
                    exit_price = target_price
                    exit_date = row_date
                    outcome = "هدف"
                    break

            result_r = round(net_result_r(entry_price, exit_price, initial_risk), 2)
            gross_r = round(gross_result_r(entry_price, exit_price, initial_risk), 2)
            trades.append(
                BacktestTrade(
                    ticker=ticker,
                    signal_date=data.index[signal_index].strftime("%Y-%m-%d"),
                    entry_date=data.index[entry_index].strftime("%Y-%m-%d"),
                    entry_price=entry_price,
                    stop_loss=round(stop_loss, 2),
                    target_price=round(target_price, 2),
                    exit_date=exit_date,
                    exit_price=round(float(exit_price), 2),
                    result_r=result_r,
                    gross_result_r=gross_r,
                    outcome=outcome,
                )
            )

        results = [trade.result_r for trade in trades]
        gross_results = [trade.gross_result_r for trade in trades]
        wins = [value for value in results if value > 0]
        losses = [value for value in results if value < 0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))

        equity = 0
        peak = 0
        max_drawdown = 0
        for value in results:
            equity += value
            peak = max(peak, equity)
            max_drawdown = min(max_drawdown, equity - peak)

        net_avg = round(sum(results) / len(results), 2) if results else 0
        gross_avg = round(sum(gross_results) / len(gross_results), 2) if gross_results else 0
        return BacktestSummary(
            ticker=ticker,
            trades=len(trades),
            win_rate=round((len(wins) / len(trades)) * 100, 1) if trades else 0,
            average_r=net_avg,
            gross_average_r=gross_avg,
            cost_per_trade_r=round(gross_avg - net_avg, 2),
            expectancy_r=net_avg,
            profit_factor=round(gross_profit / gross_loss, 2) if gross_loss > 0 else round(gross_profit, 2),
            max_drawdown_r=round(abs(max_drawdown), 2),
            sample=trades[-20:],
        )

    def scan_all(self) -> Tuple[List[StockAnalysis], List[StockAnalysis], str, MarketRegime]:
        print(f"Downloading data for {len(self.tickers)} stocks from Yahoo Finance...")
        bulk_data = self.fetch_bulk_data()
        market_regime = self.assess_market_regime(bulk_data)
        min_score = self.min_score_for_regime(market_regime)
        rs_map = self.compute_relative_strength(bulk_data)

        data_date = self.analysis_date.strftime("%Y-%m-%d")
        if not bulk_data.empty:
            max_date = bulk_data.index.max()
            if pd.notna(max_date) and max_date.strftime("%Y-%m-%d") != data_date:
                print(f"Warning: expected analysis date {data_date}, got {max_date.strftime('%Y-%m-%d')}")

        all_results = []
        fresh_data_count = 0
        stale_data_count = 0
        missing_data_count = 0
        for ticker in self.tickers:
            try:
                # Extract single ticker data from bulk dataframe
                if ticker in bulk_data.columns.get_level_values(0):
                    ticker_df = bulk_data[ticker].dropna()
                    if ticker_df.empty:
                        missing_data_count += 1
                        continue
                    if not self._has_exact_analysis_date(ticker_df):
                        stale_data_count += 1
                        latest = pd.to_datetime(ticker_df.index.max()).strftime("%Y-%m-%d") if not ticker_df.empty else "none"
                        print(
                            f"Skipping {ticker}: expected analysis date {data_date}, "
                            f"latest ticker data is {latest}"
                        )
                        continue
                    fresh_data_count += 1
                    analysis = self.analyze_ticker_data(
                        ticker, ticker_df, min_score=min_score, rs_info=rs_map.get(ticker)
                    )
                    if analysis:
                        all_results.append(analysis)
                else:
                    missing_data_count += 1
            except Exception as e:
                missing_data_count += 1
                print(f"Skipping {ticker} due to error: {e}")

        self.last_scan_stats = {
            "fresh_data_count": fresh_data_count,
            "stale_data_count": stale_data_count,
            "missing_data_count": missing_data_count,
            "applied_min_score": min_score,
        }

        # Sort results: Confidence level weight + RR ratio
        def get_sort_key(x):
            conf_weight = {"عالية": 2, "متوسطة": 1}.get(x.confidence_level, 0)
            # RS is a primary tiebreaker after score: lead with the strongest names.
            return (x.score, x.rs_rating or 0, conf_weight, x.risk_reward_ratio)

        sorted_results = sorted(
            all_results, 
            key=get_sort_key, 
            reverse=True
        )
        
        top_3 = sorted_results[:3]
        others = sorted_results[3:]
        # In a weak broad market, stay selective: cap the extra candidates list.
        if market_regime.score < WEAK_MARKET_SCORE:
            others = others[:WEAK_MARKET_MAX_RESULTS]

        # Earnings risk only matters for what we actually surface, so flag the
        # final shortlist (keeps network calls to a handful of tickers).
        self._flag_earnings_risk(top_3 + others)

        return top_3, others, data_date, market_regime
