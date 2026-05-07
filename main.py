from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from typing import List, Optional
from models import ScanResponse, TradeSetupRequest, EvaluationResponse
from scanner import TasiScanner
from tickers import get_main_market_tickers
import uvicorn

app = FastAPI(title="TASI Swing Trader API", description="AI Financial Analyst for Saudi Stock Market")

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def dashboard():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>محلل الأسهم السعودية | TASI Swing Trader</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --accent-green: #10b981;
            --accent-red: #ef4444;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --border-color: #334155;
        }

        body {
            font-family: 'Cairo', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
        }

        header {
            width: 100%;
            padding: 2.5rem 0;
            text-align: center;
            background: linear-gradient(to bottom, #1e293b, #0f172a);
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 2rem;
        }

        h1 { margin: 0; font-size: 2.8rem; letter-spacing: -0.025em; color: var(--accent-green); }
        p.subtitle { color: var(--text-secondary); margin-top: 0.75rem; font-size: 1.1rem; }

        .container {
            width: 90%;
            max-width: 1200px;
            display: flex;
            flex-direction: column;
            gap: 2rem;
        }

        .controls {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 1rem;
            margin-bottom: 1rem;
        }

        .source-select {
            background-color: var(--card-bg);
            color: var(--text-primary);
            border: 1px solid var(--border-color);
            border-radius: 0.5rem;
            padding: 0.75rem 1rem;
            font-family: 'Cairo', sans-serif;
            font-weight: 700;
        }

        button {
            background-color: var(--accent-green);
            color: white;
            border: none;
            padding: 0.75rem 2.5rem;
            border-radius: 0.5rem;
            font-weight: 700;
            font-family: 'Cairo', sans-serif;
            cursor: pointer;
            transition: transform 0.2s, background-color 0.2s;
            font-size: 1.2rem;
        }

        button:hover { background-color: #059669; transform: translateY(-1px); }
        button:disabled { background-color: var(--border-color); cursor: not-allowed; }

        .loading {
            display: none;
            text-align: center;
            padding: 3rem;
        }

        .spinner {
            border: 4px solid rgba(255, 255, 255, 0.1);
            width: 40px;
            height: 40px;
            border-radius: 50%;
            border-left-color: var(--accent-green);
            animation: spin 1s linear infinite;
            display: inline-block;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .section-title {
            font-size: 1.6rem;
            font-weight: 700;
            border-right: 5px solid var(--accent-green);
            padding-right: 1rem;
            margin-bottom: 1.5rem;
        }

        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 1.5rem;
        }

        .card {
            background-color: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 1rem;
            padding: 1.8rem;
            position: relative;
            transition: all 0.3s ease;
        }

        .card:hover { border-color: var(--accent-green); transform: translateY(-5px); }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 1.8rem;
        }

        .ticker-badge {
            background-color: var(--bg-color);
            padding: 0.25rem 0.75rem;
            border-radius: 0.4rem;
            font-weight: 700;
            color: var(--accent-green);
            border: 1px solid var(--border-color);
            font-size: 0.9rem;
        }

        .confidence-badge {
            font-size: 0.8rem;
            padding: 0.3rem 0.8rem;
            border-radius: 1rem;
            font-weight: 700;
        }

        .confidence-عالية { background-color: rgba(16, 185, 129, 0.2); color: var(--accent-green); }
        .confidence-متوسطة { background-color: rgba(245, 158, 11, 0.2); color: #f59e0b; }

        .score-badge {
            margin-top: 0.6rem;
            display: inline-block;
            background-color: rgba(59, 130, 246, 0.16);
            color: #93c5fd;
            border: 1px solid rgba(147, 197, 253, 0.24);
            padding: 0.25rem 0.7rem;
            border-radius: 0.4rem;
            font-size: 0.85rem;
            font-weight: 700;
        }

        .price-row {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 1rem;
            margin-bottom: 1.8rem;
            text-align: center;
        }

        .price-item span { display: block; font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.4rem; }
        .price-item strong { font-size: 1.2rem; }

        .level-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
            margin-bottom: 1.4rem;
        }

        .level-item {
            background-color: rgba(15, 23, 42, 0.65);
            border: 1px solid var(--border-color);
            border-radius: 0.5rem;
            padding: 0.75rem;
            text-align: center;
        }

        .level-item span { display: block; color: var(--text-secondary); font-size: 0.75rem; margin-bottom: 0.25rem; }
        .level-item strong { font-size: 0.95rem; }

        .plan-box {
            background-color: rgba(15, 23, 42, 0.72);
            border: 1px solid var(--border-color);
            border-radius: 0.6rem;
            padding: 1rem;
            margin-bottom: 1.4rem;
        }

        .plan-title {
            color: #93c5fd;
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.85rem;
        }

        .plan-list {
            list-style: none;
            padding: 0;
            margin: 0;
            display: flex;
            flex-direction: column;
            gap: 0.7rem;
        }

        .plan-list li {
            color: var(--text-secondary);
            font-size: 0.86rem;
            line-height: 1.65;
        }

        .plan-list strong {
            color: var(--text-primary);
        }

        .rr-badge {
            background-color: rgba(16, 185, 129, 0.1);
            border: 1px dashed var(--accent-green);
            padding: 0.6rem;
            text-align: center;
            border-radius: 0.6rem;
            margin-bottom: 1.8rem;
            font-size: 1rem;
        }

        .reasons {
            font-size: 0.9rem;
            color: var(--text-secondary);
            list-style: none;
            padding: 0;
            margin: 0;
        }

        .reasons li {
            margin-bottom: 0.6rem;
            padding-right: 1.5rem;
            position: relative;
        }

        .reasons li::before {
            content: "✓";
            color: var(--accent-green);
            position: absolute;
            right: 0;
            font-weight: bold;
        }

        .other-table {
            width: 100%;
            border-collapse: collapse;
            background-color: var(--card-bg);
            border-radius: 1rem;
            overflow: hidden;
            margin-bottom: 4rem;
        }

        .other-table th, .other-table td {
            padding: 1.2rem;
            text-align: right;
            border-bottom: 1px solid var(--border-color);
        }

        .other-table th { color: var(--text-secondary); font-size: 0.9rem; font-weight: 700; background-color: #1e293b; }

        @media (max-width: 768px) {
            .grid { grid-template-columns: 1fr; }
            .controls { flex-direction: column; }
            button, .source-select { width: 100%; }
        }
    </style>
</head>
<body>
    <header>
        <h1>محلل الأسهم الذكي - تاسي</h1>
        <p class="subtitle">تحليل مالي معتمد على الذكاء الاصطناعي لسوق الأسهم السعودي</p>
        <div style="margin-top: 1rem;">
            <a href="/evaluate" style="color: var(--accent-green); font-weight: 700; text-decoration: none; border: 1px solid var(--accent-green); padding: 0.5rem 1rem; border-radius: 0.5rem;">انتقل إلى المحلل الاحترافي (تقييم صفقاتك) ←</a>
        </div>
    </header>

    <div class="container">
        <div class="controls">
            <select id="sourceSelect" class="source-select">
                <option value="auto">المصدر: تلقائي</option>
                <option value="yfinance">المصدر: Yahoo Finance</option>
                <option value="investing">المصدر: Investing.com</option>
            </select>
            <button id="scanBtn" onclick="runScan()">بدء فحص الفرص السوقية</button>
        </div>

        <div id="loading" class="loading">
            <div class="spinner"></div>
            <p style="margin-top: 1rem; color: var(--text-secondary);">جاري تحليل أسهم السوق الرئيسية من ياهو فايننس... <br><small>قد يستغرق الفحص الكامل دقيقة أو أكثر حسب الاتصال وعدد الرموز المتاحة.</small></p>
        </div>

        <div id="results" style="display: none;">
            <div style="text-align: center; margin-bottom: 2rem; color: var(--text-secondary); font-weight: 700;">
                📅 تاريخ البيانات المحللة: <span id="dataDate" style="color: var(--accent-green);"></span>
            </div>
            <div class="section-title">أفضل 3 فرص للمضاربة (Swing)</div>
            <div id="topOpportunities" class="grid"></div>

            <div class="section-title" style="margin-top: 4rem;">مرشحون إضافيون للاتجاه الصاعد</div>
            <table class="other-table">
                <thead>
                    <tr>
                        <th>الشركة</th>
                        <th>سعر الدخول</th>
                        <th>وقف الخسارة</th>
                        <th>الهدف</th>
                        <th>معدل المخاطرة</th>
                        <th>الدرجة</th>
                    </tr>
                </thead>
                <tbody id="otherCandidates"></tbody>
            </table>
        </div>
    </div>

    <script>
        async function runScan() {
            const btn = document.getElementById('scanBtn');
            const loader = document.getElementById('loading');
            const resultsDiv = document.getElementById('results');
            const topDiv = document.getElementById('topOpportunities');
            const otherBody = document.getElementById('otherCandidates');
            const source = document.getElementById('sourceSelect').value;

            btn.disabled = true;
            btn.innerText = "جاري الفحص...";
            loader.style.display = "block";
            resultsDiv.style.display = "none";

            try {
                const response = await fetch(`/scan?source=${encodeURIComponent(source)}`);
                const data = await response.json();

                document.getElementById('dataDate').innerText = data.data_date;
                topDiv.innerHTML = "";
                otherBody.innerHTML = "";

                data.top_opportunities.forEach(stock => {
                    const card = `
                        <div class="card">
                            <div class="card-header">
                                <div>
                                    <div class="ticker-badge">${stock.ticker}</div>
                                    <div style="margin-top: 0.6rem; font-weight: 700; font-size: 1.2rem;">${stock.stock_name}</div>
                                    <div class="score-badge">درجة الفرصة ${stock.score}/100</div>
                                </div>
                                <span class="confidence-badge confidence-${stock.confidence_level}">ثقة ${stock.confidence_level}</span>
                            </div>
                            <div class="price-row">
                                <div class="price-item"><span>سعر الدخول</span><strong>${stock.entry_price}</strong></div>
                                <div class="price-item"><span style="color:var(--accent-red)">وقف الخسارة</span><strong>${stock.stop_loss}</strong></div>
                                <div class="price-item"><span style="color:var(--accent-green)">الهدف المتوقع</span><strong>${stock.target_price}</strong></div>
                            </div>
                            <div class="level-row">
                                <div class="level-item"><span>الدعم</span><strong>${stock.support_level}</strong></div>
                                <div class="level-item"><span>المقاومة</span><strong>${stock.resistance_level}</strong></div>
                                <div class="level-item"><span>ATR</span><strong>${stock.atr}</strong></div>
                            </div>
                            <div class="rr-badge">معدل الربح إلى المخاطرة: <strong>${stock.risk_reward_ratio}</strong></div>
                            <div class="plan-box">
                                <div class="plan-title">خطة تداول لليوم التالي: ${stock.next_day_plan.watch_stock}</div>
                                <ul class="plan-list">
                                    <li><strong>شرط الدخول:</strong> ${stock.next_day_plan.entry_condition}</li>
                                    <li><strong>نقطة الإلغاء:</strong> ${stock.next_day_plan.invalidation_condition}</li>
                                    <li><strong>الهدف:</strong> ${stock.next_day_plan.target_plan}</li>
                                    <li><strong>فجوة صاعدة:</strong> ${stock.next_day_plan.gap_up_plan}</li>
                                    <li><strong>فجوة هابطة:</strong> ${stock.next_day_plan.gap_down_plan}</li>
                                    <li><strong>إدارة المخاطر:</strong> ${stock.next_day_plan.risk_note}</li>
                                </ul>
                            </div>
                            <ul class="reasons">
                                ${stock.key_reasons.map(r => `<li>${r}</li>`).join('')}
                            </ul>
                        </div>
                    `;
                    topDiv.innerHTML += card;
                });

                data.other_candidates.forEach(stock => {
                    const row = `
                        <tr>
                            <td style="font-weight: 700;">
                                <div style="color: var(--accent-green);">${stock.stock_name}</div>
                                <div style="font-size: 0.7rem; color: var(--text-secondary);">${stock.ticker}</div>
                            </td>
                            <td>${stock.entry_price}</td>
                            <td style="color: var(--accent-red)">${stock.stop_loss}</td>
                            <td style="color: var(--accent-green)">${stock.target_price}</td>
                            <td><strong>${stock.risk_reward_ratio}</strong></td>
                            <td><strong>${stock.score}/100</strong></td>
                        </tr>
                    `;
                    otherBody.innerHTML += row;
                });

                resultsDiv.style.display = "block";
            } catch (error) {
                alert("حدث خطأ أثناء جلب البيانات. تأكد من تشغيل الخادم.");
            } finally {
                btn.disabled = false;
                btn.innerText = "إعادة فحص السوق";
                loader.style.display = "none";
            }
        }
    </script>
</body>
</html>
"""

@app.get("/evaluate", response_class=HTMLResponse, tags=["UI"])
async def evaluation_page():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>التقييم الاحترافي | TASI Analyst</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --accent-green: #10b981;
            --accent-red: #ef4444;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --border-color: #334155;
        }

        body {
            font-family: 'Cairo', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 0;
            min-height: 100vh;
        }

        header {
            padding: 2rem;
            text-align: center;
            background: #1e293b;
            border-bottom: 2px solid var(--accent-green);
        }

        .container {
            max-width: 900px;
            margin: 2rem auto;
            padding: 0 1rem;
        }

        .form-card {
            background: var(--card-bg);
            padding: 2rem;
            border-radius: 1rem;
            border: 1px solid var(--border-color);
            margin-bottom: 2rem;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        label { font-weight: 600; color: var(--text-secondary); }

        input, select {
            background: var(--bg-color);
            border: 1px solid var(--border-color);
            padding: 0.8rem;
            border-radius: 0.5rem;
            color: white;
            font-family: 'Cairo', sans-serif;
        }

        button {
            background: var(--accent-green);
            color: white;
            border: none;
            padding: 1rem;
            border-radius: 0.5rem;
            font-weight: 700;
            cursor: pointer;
            margin-top: 1.5rem;
            width: 100%;
            font-family: 'Cairo', sans-serif;
            font-size: 1.1rem;
        }

        .report-section {
            display: none;
            margin-top: 2rem;
        }

        .step-card {
            background: var(--card-bg);
            border-right: 4px solid var(--border-color);
            padding: 1.5rem;
            margin-bottom: 1rem;
            border-radius: 0.5rem;
        }

        .step-card.Positive { border-right-color: var(--accent-green); }
        .step-card.Negative { border-right-color: var(--accent-red); }
        .step-card.Neutral { border-right-color: #f59e0b; }

        .step-title { font-weight: 700; font-size: 1.1rem; margin-bottom: 0.5rem; color: var(--accent-green); }
        .step-content { color: var(--text-secondary); line-height: 1.6; white-space: pre-wrap; }

        .score-box {
            text-align: center;
            padding: 2rem;
            background: var(--bg-color);
            border-radius: 1rem;
            border: 2px solid var(--accent-green);
            margin-bottom: 2rem;
        }

        .score-value { font-size: 3rem; font-weight: 800; color: var(--accent-green); }
        .recommendation { font-size: 1.5rem; font-weight: 700; margin-top: 0.5rem; }

        .nav-links {
            margin-bottom: 2rem;
            text-align: center;
        }

        .nav-links a {
            color: var(--accent-green);
            text-decoration: none;
            margin: 0 1rem;
            font-weight: 600;
        }

        .loading { display: none; text-align: center; margin: 2rem 0; }
        
        .spinner {
            border: 4px solid rgba(255, 255, 255, 0.1);
            width: 40px;
            height: 40px;
            border-radius: 50%;
            border-left-color: var(--accent-green);
            animation: spin 1s linear infinite;
            display: inline-block;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <header>
        <h1>المحلل الفني الاحترافي</h1>
        <p>تقييم نقدي متعمق لصفقاتك في سوق الأسهم السعودي</p>
    </header>

    <div class="container">
        <div class="nav-links">
            <a href="/">← العودة للوحة التحليل العام</a>
        </div>

        <div class="form-card">
            <div class="form-grid">
                <div class="form-group">
                    <label>رمز السهم (مثال: 1120.SR)</label>
                    <input type="text" id="ticker" placeholder="1120.SR" value="1120.SR">
                </div>
                <div class="form-group">
                    <label>سعر الدخول</label>
                    <input type="number" id="entry" step="0.01">
                </div>
                <div class="form-group">
                    <label>وقف الخسارة</label>
                    <input type="number" id="sl" step="0.01">
                </div>
                <div class="form-group">
                    <label>الهدف</label>
                    <input type="number" id="target" step="0.01">
                </div>
            </div>
            <button onclick="evaluateTrade()">تقييم الصفقة الآن</button>
        </div>

        <div id="loading" class="loading">
            <div class="spinner"></div>
            <p>جاري التحليل النقدي للصفقة بمنظور المؤسسات المالية...</p>
        </div>

        <div id="report" class="report-section">
            <div class="score-box">
                <div style="color: var(--text-secondary); margin-bottom: 0.5rem;">تحليل سهم <span id="reportStockName" style="color: white; font-weight: 700;"></span></div>
                <div style="display: flex; justify-content: center; gap: 2rem; margin-bottom: 1.5rem; font-size: 0.9rem;">
                    <div>سعر السوق الحالي: <span id="marketPrice" style="color: var(--accent-green); font-weight: 700;"></span></div>
                    <div>سعر دخولك: <span id="userEntry" style="color: #f59e0b; font-weight: 700;"></span></div>
                </div>
                <div style="color: var(--text-secondary)">درجة جودة الصفقة</div>
                <div id="finalScore" class="score-value">0/10</div>
                <div id="finalRec" class="recommendation">هل أدخل الصفقة؟ --</div>
            </div>
            <div id="stepsContainer"></div>
        </div>
    </div>

    <script>
        async function evaluateTrade() {
            const req = {
                ticker: document.getElementById('ticker').value,
                entry_price: parseFloat(document.getElementById('entry').value),
                stop_loss: parseFloat(document.getElementById('sl').value),
                target_price: parseFloat(document.getElementById('target').value)
            };

            if (!req.ticker || !req.entry_price || !req.stop_loss || !req.target_price) {
                alert("يرجى ملء جميع الحقول");
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('report').style.display = 'none';

            try {
                const response = await fetch('/api/evaluate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(req)
                });
                const data = await response.json();

                document.getElementById('reportStockName').innerText = data.stock_name + " (" + data.ticker + ")";
                document.getElementById('marketPrice').innerText = data.current_price + " ر.س";
                document.getElementById('userEntry').innerText = req.entry_price + " ر.س";
                document.getElementById('finalScore').innerText = data.score + "/10";
                document.getElementById('finalRec').innerText = "هل أدخل الصفقة؟ " + data.recommendation;
                
                const container = document.getElementById('stepsContainer');
                container.innerHTML = "";
                
                data.steps.forEach(step => {
                    const stepDiv = `
                        <div class="step-card ${step.status}">
                            <div class="step-title">${step.title}</div>
                            <div class="step-content">${step.content}</div>
                        </div>
                    `;
                    container.innerHTML += stepDiv;
                });

                document.getElementById('report').style.display = 'block';
            } catch (error) {
                alert("حدث خطأ أثناء التقييم");
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }
    </script>
</body>
</html>
"""

@app.post("/api/evaluate", response_model=EvaluationResponse, tags=["Analysis"])
async def api_evaluate_setup(setup: TradeSetupRequest):
    """
    Critically evaluates a trade setup.
    """
    scanner = TasiScanner([])
    result = scanner.evaluate_trade_setup(setup.ticker, setup.entry_price, setup.stop_loss, setup.target_price)
    return result

@app.get("/scan", response_model=ScanResponse, tags=["Analysis"])
async def scan_market(limit: Optional[int] = None, source: str = "auto"):
    """
    Scans the TASI market for swing trading opportunities based on the strategy in GEMINI.md.
    """
    main_market_tickers = get_main_market_tickers()
    tickers_to_scan = main_market_tickers[:limit] if limit else main_market_tickers
    scanner = TasiScanner(tickers_to_scan, data_source=source)
    top_3, others, data_date = scanner.scan_all()
    
    market_overview = f"تم فحص {len(tickers_to_scan)} سهم من السوق الرئيسية. مصدر البيانات: {scanner.data_source}. تم العثور على {len(top_3) + len(others)} فرص."
    
    return ScanResponse(
        top_opportunities=top_3,
        other_candidates=others,
        market_overview=market_overview,
        data_date=data_date
    )

@app.post("/scan-custom", response_model=ScanResponse, tags=["Analysis"])
async def scan_custom_tickers(tickers: List[str], source: str = "auto"):
    """
    Scans a custom list of TASI tickers. Tickers should follow the format 'XXXX.SR'.
    """
    scanner = TasiScanner(tickers, data_source=source)
    top_3, others, data_date = scanner.scan_all()
    
    market_overview = f"تم فحص {len(tickers)} سهم مخصص. مصدر البيانات: {scanner.data_source}. تم العثور على {len(top_3) + len(others)} فرص."
    
    return ScanResponse(
        top_opportunities=top_3,
        other_candidates=others,
        market_overview=market_overview,
        data_date=data_date
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
