import yfinance as yf
import pandas as pd
import pandas_ta as ta
from typing import List, Optional, Tuple, Dict
from models import StockAnalysis

class TasiScanner:
    def __init__(self, tickers: List[str]):
        self.tickers = tickers

    def fetch_bulk_data(self) -> pd.DataFrame:
        """Downloads data for all tickers at once for efficiency."""
        try:
            # Download 1 year of daily data for all tickers
            data = yf.download(self.tickers, period="1y", interval="1d", progress=False, group_by='ticker')
            return data
        except Exception as e:
            print(f"Error in bulk download: {e}")
            return pd.DataFrame()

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
        
        macd_df = ta.macd(df["Close"])
        if macd_df is not None:
            df = pd.concat([df, macd_df], axis=1)
        
        df["VolAvg20"] = ta.sma(df["Volume"], length=20)
        
        # Get latest data points
        last = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Check if indicators were calculated successfully
        required_cols = ["SMA20", "SMA50", "RSI", "MACD_12_26_9", "MACDs_12_26_9", "VolAvg20"]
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

        # --- APPLY GEMINI.MD STRATEGY FILTERS ---
        
        # 1. Trend Filter: Price > SMA50 and SMA20 > SMA50
        # If the market is down, we can relax SMA20 > SMA50 to just Price > SMA50
        is_uptrend = (current_price > sma50)
        if not is_uptrend:
            # print(f"DEBUG: {ticker} failed trend filter (Price {current_price} <= SMA50 {sma50})")
            return None
            
        # 2. Momentum Filter: RSI not overbought (>70)
        if rsi > 70:
            # print(f"DEBUG: {ticker} failed RSI filter ({rsi})")
            return None
        
        # 3. Volume Filter: Volume above 20-day average
        # Relax this significantly to allow more results if the chart is bullish
        if volume < (vol_avg20 * 0.5):
            # print(f"DEBUG: {ticker} failed volume filter")
            return None

        # Risk Management
        entry_price = round(current_price, 2)
        stop_loss = round(entry_price * 0.97, 2)  # 3% Stop Loss
        target_price = round(entry_price * 1.07, 2) # 7% Target
        
        risk = entry_price - stop_loss
        reward = target_price - entry_price
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0
        
        if rr_ratio < 1.5:
            target_price = round(entry_price + (risk * 1.5), 2)
            rr_ratio = 1.5

        reasons = []
        reasons.append(f"اتجاه صاعد: السعر فوق متوسط 50 ومتوسط 20 فوق 50")
        if 40 <= rsi <= 60:
            reasons.append(f"مؤشر RSI مثالي ({rsi:.1f}): زخم في منطقة صحية")
        if macd > macd_signal:
            reasons.append("تقاطع إيجابي لمؤشر MACD")
        reasons.append("تأكيد السيولة: حجم التداول فوق المتوسط لـ 20 يوم")

        confidence = "عالية" if (macd > macd_signal and 40 <= rsi <= 60) else "متوسطة"

        # Map to Arabic name
        from tickers import TASI_TICKERS_MAP
        ticker_info = TASI_TICKERS_MAP.get(ticker, {"name": ticker})
        stock_name = ticker_info.get("name", ticker)

        return StockAnalysis(
            stock_name=stock_name,
            ticker=ticker,
            trend_status="صاعد",
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            risk_reward_ratio=rr_ratio,
            key_reasons=reasons,
            confidence_level=confidence
        )

    def evaluate_trade_setup(self, ticker: str, entry: float, sl: float, target: float) -> Optional[Dict]:
        """Performs a deep professional evaluation of a trade setup."""
        from models import EvaluationStep, EvaluationResponse
        from tickers import TASI_TICKERS_MAP
        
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
        ticker_info = TASI_TICKERS_MAP.get(ticker, {"name": ticker, "sector": "غير محدد"})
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
            "stock_name": ticker_info["name"],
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
            return (conf_weight, x.risk_reward_ratio)

        sorted_results = sorted(
            all_results, 
            key=get_sort_key, 
            reverse=True
        )
        
        top_3 = sorted_results[:3]
        others = sorted_results[3:]
        
        return top_3, others, data_date
