import os
import tempfile
from datetime import datetime, timedelta

import yfinance as yf
import pandas as pd

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "tasi_numba_cache"))

import pandas_ta as ta
from typing import List, Optional, Tuple, Dict
from models import NextDayTradePlan, StockAnalysis

class TasiScanner:
    def __init__(self, tickers: List[str], data_source: str = "auto"):
        self.tickers = tickers
        self.batch_size = 60
        self.data_source = data_source if data_source in {"auto", "yfinance", "investing"} else "auto"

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

    def _fetch_yfinance_data(self) -> pd.DataFrame:
        """Downloads data from Yahoo Finance in batches for reliability."""
        if not self.tickers:
            return pd.DataFrame()

        frames = []
        try:
            for start in range(0, len(self.tickers), self.batch_size):
                batch = self.tickers[start:start + self.batch_size]
                data = yf.download(batch, period="1y", interval="1d", progress=False, group_by='ticker')
                if not data.empty:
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
        df["RSI"] = ta.rsi(df["Close"], length=14)
        df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        
        macd_df = ta.macd(df["Close"])
        if macd_df is not None:
            df = pd.concat([df, macd_df], axis=1)
        
        df["VolAvg20"] = ta.sma(df["Volume"], length=20)
        
        # Get latest data points
        last = df.iloc[-1]
        # Check if indicators were calculated successfully
        required_cols = ["SMA20", "SMA50", "RSI", "ATR", "MACD_12_26_9", "MACDs_12_26_9", "VolAvg20"]
        if not all(col in df.columns for col in required_cols):
            return None

        current_price = float(last["Close"])
        sma20 = float(last["SMA20"])
        sma50 = float(last["SMA50"])
        rsi = float(last["RSI"])
        volume = float(last["Volume"])
        vol_avg20 = float(last["VolAvg20"])
        macd = float(last["MACD_12_26_9"])
        macd_signal = float(last["MACDs_12_26_9"])
        atr = float(last["ATR"])

        if any(pd.isna(value) for value in [current_price, sma20, sma50, rsi, volume, vol_avg20, macd, macd_signal, atr]):
            return None

        # --- APPLY GEMINI.MD STRATEGY FILTERS ---
        
        # 1. Trend Filter: Price > SMA50 and SMA20 > SMA50
        is_uptrend = current_price > sma50 and sma20 > sma50
        if not is_uptrend:
            return None
            
        # 2. Momentum Filter: RSI not overbought (>70)
        if rsi > 70:
            return None
        
        # 3. Volume Filter: Volume above 20-day average
        if volume < vol_avg20:
            return None

        support_level, resistance_level = self._nearest_levels(df, current_price)
        near_support_pct = ((current_price - support_level) / current_price) * 100 if current_price else 0
        upside_to_resistance_pct = ((resistance_level - current_price) / current_price) * 100 if current_price else 0
        is_breakout = current_price >= resistance_level * 0.995
        is_bounce_zone = 0 <= near_support_pct <= 4

        # Risk Management
        entry_price = round(current_price, 2)
        atr_stop = entry_price - (atr * 1.2)
        support_stop = support_level * 0.985
        stop_loss = round(max(min(atr_stop, support_stop), entry_price * 0.95), 2)
        target_candidate = resistance_level if resistance_level > entry_price else entry_price + (atr * 2.5)
        target_price = round(max(target_candidate, entry_price * 1.05), 2)
        
        risk = entry_price - stop_loss
        reward = target_price - entry_price
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0
        
        if rr_ratio < 1.5:
            target_price = round(entry_price + (risk * 1.5), 2)
            rr_ratio = 1.5

        score = 0
        score += 25
        score += 15 if sma20 > sma50 else 0
        score += 15 if 40 <= rsi <= 60 else 8
        score += 15 if macd > macd_signal else 5
        score += 15 if volume >= vol_avg20 * 1.5 else 10
        score += 10 if is_bounce_zone or is_breakout else 4
        score += 5 if rr_ratio >= 2 else 3
        score = min(score, 100)

        reasons = []
        reasons.append(f"اتجاه صاعد: السعر {current_price:.2f} فوق SMA50 ({sma50:.2f}) و SMA20 فوق SMA50")
        if 40 <= rsi <= 60:
            reasons.append(f"مؤشر RSI مثالي ({rsi:.1f}): زخم في منطقة صحية")
        if macd > macd_signal:
            reasons.append("تقاطع إيجابي لمؤشر MACD")
        if is_bounce_zone:
            reasons.append(f"السعر قريب من دعم حديث عند {support_level:.2f}")
        elif is_breakout:
            reasons.append(f"اختراق/اقتراب من مقاومة حديثة عند {resistance_level:.2f}")
        elif upside_to_resistance_pct > 3:
            reasons.append(f"مساحة صعود قبل المقاومة القريبة: {upside_to_resistance_pct:.1f}%")
        reasons.append(f"تأكيد السيولة: الحجم {volume:,.0f} فوق متوسط 20 يوم ({vol_avg20:,.0f})")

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
            confidence_level=confidence
        )

    def evaluate_trade_setup(self, ticker: str, entry: float, sl: float, target: float) -> Optional[Dict]:
        """Performs a deep professional evaluation of a trade setup."""
        from models import EvaluationStep, EvaluationResponse
        from tickers import TASI_TICKERS_MAP, get_stock_display_name
        
        # 1. Market Context (TASI Trend)
        try:
            tasi_df = yf.download("^TASI.SR", period="1y", interval="1d", progress=False)
            if isinstance(tasi_df.columns, pd.MultiIndex):
                tasi_df.columns = tasi_df.columns.get_level_values(0)
            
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
        df = yf.download(ticker, period="1y", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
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

    def scan_all(self) -> Tuple[List[StockAnalysis], List[StockAnalysis], str]:
        print(f"Downloading data for {len(self.tickers)} stocks from Yahoo Finance...")
        bulk_data = self.fetch_bulk_data()
        
        data_date = "غير متوفر"
        if not bulk_data.empty:
            # Get the max date from the index and format it
            max_date = bulk_data.index.max()
            if pd.notna(max_date):
                data_date = max_date.strftime('%Y-%m-%d')

        all_results = []
        for ticker in self.tickers:
            try:
                # Extract single ticker data from bulk dataframe
                if ticker in bulk_data.columns.get_level_values(0):
                    ticker_df = bulk_data[ticker].dropna()
                    analysis = self.analyze_ticker_data(ticker, ticker_df)
                    if analysis:
                        all_results.append(analysis)
            except Exception as e:
                print(f"Skipping {ticker} due to error: {e}")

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
        
        return top_3, others, data_date
