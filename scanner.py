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
        self.last_scan_stats = {
            "fresh_data_count": 0,
            "stale_data_count": 0,
            "missing_data_count": 0,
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
            return self._fetch_investing_data()

        yfinance_data = self._fetch_yfinance_data()
        if self.data_source == "yfinance" or not yfinance_data.empty:
            return yfinance_data

        return self._fetch_investing_data()

    def _flatten_price_data(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = filter_to_analysis_date(data, self.analysis_date, require_exact=True)
        return data.dropna(subset=["Close"])

    def assess_market_regime(self, bulk_data: Optional[pd.DataFrame] = None) -> MarketRegime:
        reasons = []
        score = 0
        data_date = "غير متوفر"
        tasi_close = None
        tasi_sma50 = None
        tasi_sma200 = None

        try:
            tasi_df = yf.download("^TASI.SR", period="1y", interval="1d", progress=False, repair=True)
            tasi_df = self._flatten_price_data(tasi_df)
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

    def analyze_ticker_data(self, ticker: str, ticker_df: pd.DataFrame) -> Optional[StockAnalysis]:
        """Analyzes a single ticker's dataframe."""
        if ticker_df.empty or len(ticker_df) < 50:
            return None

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

        support_level, resistance_level = self._nearest_levels(df, current_price)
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
        score = min(score, 100)
        if score < 82:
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

        confidence = "عالية" if score >= 80 else "متوسطة"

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
        )

    def evaluate_trade_setup(self, ticker: str, entry: float, sl: float, target: float) -> Optional[Dict]:
        """Performs a deep professional evaluation of a trade setup."""
        from models import EvaluationStep, EvaluationResponse
        from tickers import TASI_TICKERS_MAP, get_stock_display_name
        
        # 1. Market Context (TASI Trend)
        try:
            tasi_df = yf.download("^TASI.SR", period="1y", interval="1d", progress=False, repair=True)
            if isinstance(tasi_df.columns, pd.MultiIndex):
                tasi_df.columns = tasi_df.columns.get_level_values(0)
            
            tasi_df = filter_to_analysis_date(tasi_df, self.analysis_date, require_exact=True)
            tasi_df = tasi_df.dropna(subset=['Close'])
            
            if tasi_df.empty or len(tasi_df) < 50:
                market_step = EvaluationStep(
                    title="1. سياق السوق (TASI)",
                    content="تعذر جلب بيانات المؤشر العام حالياً من ياهو فايننس.",
                    status="Neutral"
                )
            else:
                tasi_last = tasi_df.iloc[-1]["Close"]
                tasi_sma50_series = ta.sma(tasi_df["Close"], length=50)
                tasi_sma50 = tasi_sma50_series.iloc[-1] if tasi_sma50_series is not None else 0
                
                tasi_trend = "صاعد" if tasi_last > tasi_sma50 else "هابط/عرضي"
                tasi_status = "Positive" if tasi_last > tasi_sma50 else "Negative"
                
                tasi_last_date = tasi_df.index.max().strftime('%Y-%m-%d')
                market_step = EvaluationStep(
                    title="1. سياق السوق (TASI)",
                    content=f"تاريخ البيانات: {tasi_last_date}\nالمؤشر العام حالياً في مسار {tasi_trend}. السعر {tasi_last:.0f} مقارنة بمتوسط 50 يوم ({tasi_sma50:.0f}).",
                    status=tasi_status
                )
        except Exception as e:
            print(f"Error fetching TASI: {e}")
            market_step = EvaluationStep(
                title="1. سياق السوق (TASI)",
                content="حدث خطأ أثناء محاولة جلب بيانات المؤشر العام.",
                status="Neutral"
            )

        # 2. Sector Analysis
        ticker_info = TASI_TICKERS_MAP.get(ticker, {"name": get_stock_display_name(ticker), "sector": "غير محدد"})
        sector = ticker_info.get("sector", "غير محدد")
        sector_step = EvaluationStep(
            title="2. تحليل القطاع",
            content=f"السهم ينتمي لقطاع {sector}. يجب التأكد من تدفق السيولة لهذا القطاع حالياً.",
            status="Neutral"
        )

        # 3. Technical Validation
        df = yf.download(ticker, period="1y", interval="1d", progress=False, repair=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = filter_to_analysis_date(df, self.analysis_date, require_exact=True)
        df = df.dropna(subset=['Close'])
            
        if df.empty: return None
        
        df["SMA20"] = ta.sma(df["Close"], length=20)
        df["SMA50"] = ta.sma(df["Close"], length=50)
        df["SMA200"] = ta.sma(df["Close"], length=200)
        df["RSI"] = ta.rsi(df["Close"], length=14)
        macd = ta.macd(df["Close"])
        df = pd.concat([df, macd], axis=1)
        
        last = df.iloc[-1]
        price = last["Close"]
        rsi = last["RSI"]
        sma20, sma50, sma200 = last["SMA20"], last["SMA50"], last["SMA200"]
        
        tech_points = []
        tech_status = "Neutral"
        score = 0
        
        if price > sma50: 
            tech_points.append("السعر فوق متوسط 50 (إيجابي)")
            score += 2
        else:
            tech_points.append("السعر تحت متوسط 50 (سلبي)")
            
        if rsi > 70: 
            tech_points.append("RSI متضخم (مخاطرة عالية)")
        elif 40 <= rsi <= 60:
            tech_points.append("RSI في مناطق صحية")
            score += 1
            
        if last["MACD_12_26_9"] > last["MACDs_12_26_9"]:
            tech_points.append("MACD فوق خط الإشارة (زخم إيجابي)")
            score += 1

        tech_step = EvaluationStep(
            title="3. التأكيد الفني",
            content="\n".join(tech_points),
            status="Positive" if score >= 3 else "Negative"
        )

        # 4. Risk Assessment
        risk = entry - sl
        reward = target - entry
        rr = round(reward / risk, 2) if risk > 0 else 0
        
        risk_status = "Positive" if rr >= 1.5 else "Negative"
        risk_content = f"معدل الربح للمخاطرة: {rr}. "
        if rr < 1.5:
            risk_content += "المخاطرة عالية جداً مقارنة بالربح المستهدف."
        else:
            risk_content += "توزيع المخاطرة جيد ومنطقي."
        
        risk_step = EvaluationStep(
            title="4. تقييم المخاطر",
            content=risk_content,
            status=risk_status
        )

        # 5. Smart Money Perspective
        vol_avg_series = ta.sma(df["Volume"], length=20)
        vol_avg = vol_avg_series.iloc[-1] if vol_avg_series is not None and len(vol_avg_series) > 0 else 0
        last_vol = last["Volume"]
        sm_content = ""
        if vol_avg > 0 and last_vol > vol_avg * 1.5:
            sm_content = "يوجد دخول سيولة ذكية واضحة (حجم تداول عالٍ)."
            score += 2
        else:
            sm_content = "حجم التداول اعتيادي، لا توجد إشارات قوية لتراكم السيولة حالياً."
            
        sm_step = EvaluationStep(
            title="5. منظور الأموال الذكية",
            content=sm_content,
            status="Positive" if last_vol > vol_avg else "Neutral"
        )

        # 6. Trade Quality Score
        final_score = min(max(score + int(rr), 1), 10)
        recommendation = "نعم (YES)" if final_score >= 7 else "لا (NO)"
        
        score_step = EvaluationStep(
            title="6. درجة جودة الصفقة",
            content=f"الدرجة النهائية: {final_score}/10. التوصية: {recommendation}",
            status="Positive" if final_score >= 7 else "Negative"
        )

        # 7. Suggestions
        suggestions = []
        if rr < 1.5:
            suggestions.append("ارفع الهدف أو قلص وقف الخسارة لتحسين نسبة المخاطرة.")
        if rsi > 65:
            suggestions.append("انتظر تهدئة المؤشرات (RSI) قبل الدخول.")
        if price < sma50:
            suggestions.append("لا تدخل حتى يغلق السعر فوق متوسط 50 يوم للتأكيد.")
        
        sug_step = EvaluationStep(
            title="7. مقترحات التحسين",
            content="\n".join(suggestions) if suggestions else "الصفقة مدروسة بشكل جيد فنيًا.",
            status="Neutral"
        )

        return {
            "stock_name": get_stock_display_name(ticker),
            "ticker": ticker,
            "current_price": round(float(price), 2),
            "score": final_score,
            "recommendation": recommendation,
            "steps": [market_step, sector_step, tech_step, risk_step, sm_step, score_step, sug_step],
            "summary": f"بناءً على المعطيات الفنية، هذه الصفقة حصلت على تقييم {final_score}/10. " + 
                       ("تعتبر فرصة جيدة للمتابعة." if final_score >= 7 else "يُنصح بالحذر والبحث عن فرص أفضل.")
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

            result_r = round((exit_price - entry_price) / initial_risk, 2)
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
                    outcome=outcome,
                )
            )

        results = [trade.result_r for trade in trades]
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

        return BacktestSummary(
            ticker=ticker,
            trades=len(trades),
            win_rate=round((len(wins) / len(trades)) * 100, 1) if trades else 0,
            average_r=round(sum(results) / len(results), 2) if results else 0,
            expectancy_r=round(sum(results) / len(results), 2) if results else 0,
            profit_factor=round(gross_profit / gross_loss, 2) if gross_loss > 0 else round(gross_profit, 2),
            max_drawdown_r=round(abs(max_drawdown), 2),
            sample=trades[-20:],
        )

    def scan_all(self) -> Tuple[List[StockAnalysis], List[StockAnalysis], str, MarketRegime]:
        print(f"Downloading data for {len(self.tickers)} stocks from Yahoo Finance...")
        bulk_data = self.fetch_bulk_data()
        market_regime = self.assess_market_regime(bulk_data)
        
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
                    analysis = self.analyze_ticker_data(ticker, ticker_df)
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
        }

        # Sort results: Confidence level weight + RR ratio
        def get_sort_key(x):
            conf_weight = {"عالية": 2, "متوسطة": 1}.get(x.confidence_level, 0)
            return (x.score, conf_weight, x.risk_reward_ratio)

        sorted_results = sorted(
            all_results, 
            key=get_sort_key, 
            reverse=True
        )
        
        top_3 = sorted_results[:3]
        others = sorted_results[3:]
        
        return top_3, others, data_date, market_regime
