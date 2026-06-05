import importlib.util
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from config import APP_NAME, DB_PATH, SCAN_RECOMMENDATIONS
from market_calendar import previous_saudi_trading_day
from models import (
    BacktestSummary,
    HealthResponse,
    ImprovementSuggestion,
    MLPredictionResponse,
    MLTrainRequest,
    MLTrainResponse,
    PortfolioRiskRequest,
    PortfolioRiskResponse,
    PositionSizeRequest,
    PositionSizeResponse,
    RecommendationPerformanceResponse,
    ScanHistoryItem,
    ScanResponse,
    StrategyPerformanceResponse,
    TradeSetupRequest,
    EvaluationResponse,
)
from ml_models import list_model_artifacts, predict_latest, train_swing_models
from portfolio import analyze_portfolio_risk
from risk import calculate_position_size
from scanner import TasiScanner
from storage import init_db, list_scan_history, save_scan_run
from tickers import STATIC_MAIN_MARKET_TICKERS, get_main_market_tickers
from tracking import evaluate_recommendations, evaluate_strategy_performance
import uvicorn

app = FastAPI(title="TASI Swing Trader API", description="AI Financial Analyst for Saudi Stock Market")
init_db()

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _render_template(name: str) -> str:
    return (TEMPLATES_DIR / name).read_text(encoding="utf-8")


def _dependency_status() -> dict:
    return {
        name: bool(importlib.util.find_spec(name))
        for name in ["fastapi", "uvicorn", "yfinance", "pandas", "pandas_ta", "sklearn", "joblib"]
    }


def _apply_ml_overlay(stocks, model_name: str, limit: int):
    enriched = []
    for stock in stocks[: max(limit, 0)]:
        try:
            prediction = predict_latest(stock.ticker, model_name=model_name)
            stock.ml_success_probability = prediction.probability_success
            stock.ml_model_signal = prediction.signal
            stock.key_reasons.append(
                f"إشارة تعلم الآلة: {prediction.signal} باحتمال نجاح {prediction.probability_success:.2f}%"
            )
        except (FileNotFoundError, ValueError) as exc:
            stock.ml_model_signal = "غير متاح"
            stock.key_reasons.append(f"إشارة تعلم الآلة غير متاحة: {exc}")
        enriched.append(stock)
    return enriched + stocks[max(limit, 0):]

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def dashboard():
    return _render_template("dashboard.html")

@app.get("/evaluate", response_class=HTMLResponse, tags=["UI"])
async def evaluation_page():
    return _render_template("evaluate.html")

@app.get("/tracking", response_class=HTMLResponse, tags=["UI"])
async def tracking_page():
    return _render_template("tracking.html")

@app.get("/strategy", response_class=HTMLResponse, tags=["UI"])
async def strategy_page():
    return _render_template("strategy.html")

@app.post("/api/evaluate", response_model=EvaluationResponse, tags=["Analysis"])
async def api_evaluate_setup(setup: TradeSetupRequest):
    """
    Critically evaluates a trade setup.
    """
    scanner = TasiScanner([])
    result = scanner.evaluate_trade_setup(setup.ticker, setup.entry_price, setup.stop_loss, setup.target_price)
    return result

@app.post("/api/position-size", response_model=PositionSizeResponse, tags=["Risk"])
async def api_position_size(request: PositionSizeRequest):
    """
    Calculates position size from account size, risk percentage, entry, and stop.
    """
    return calculate_position_size(request)

@app.post("/api/portfolio-risk", response_model=PortfolioRiskResponse, tags=["Risk"])
async def api_portfolio_risk(request: PortfolioRiskRequest):
    """
    Aggregates open positions into total open risk, sector exposure, and crowding,
    flagging breaches of portfolio-level limits before new entries are allowed.
    """
    return analyze_portfolio_risk(request)

@app.get("/api/backtest/{ticker}", response_model=BacktestSummary, tags=["Backtesting"])
async def api_backtest_ticker(ticker: str, max_hold_days: int = 10):
    """
    Runs a simple historical test for the scanner strategy on one ticker.
    """
    scanner = TasiScanner([ticker])
    return scanner.backtest_ticker(ticker, max_hold_days=max_hold_days)

@app.get("/api/scan-history", response_model=List[ScanHistoryItem], tags=["Analysis"])
async def api_scan_history(limit: int = 20):
    """
    Returns saved scan runs from the local SQLite database.
    """
    return list_scan_history(limit=limit)

@app.get("/api/recommendations/performance", response_model=RecommendationPerformanceResponse, tags=["Analysis"])
async def api_recommendation_performance(
    tickers: Optional[str] = None,
    scan_id: Optional[int] = None,
    limit: int = 50,
    max_hold_days: int = 10,
):
    """
    Evaluates saved recommendations against later prices and classifies each as success, failed, open, or not triggered.
    """
    ticker_list = [ticker.strip().upper() for ticker in tickers.split(",") if ticker.strip()] if tickers else None
    return evaluate_recommendations(
        tickers=ticker_list,
        scan_id=scan_id,
        limit=limit,
        max_hold_days=max_hold_days,
    )

@app.get("/api/strategy/performance", response_model=StrategyPerformanceResponse, tags=["Analysis"])
async def api_strategy_performance(
    tickers: Optional[str] = None,
    scan_id: Optional[int] = None,
    limit: int = 200,
    max_hold_days: int = 10,
):
    """
    Aggregates recommendation tracking into strategy-level metrics.
    """
    ticker_list = [ticker.strip().upper() for ticker in tickers.split(",") if ticker.strip()] if tickers else None
    return evaluate_strategy_performance(
        tickers=ticker_list,
        scan_id=scan_id,
        limit=limit,
        max_hold_days=max_hold_days,
    )

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def api_health():
    """
    Reports operational health, dependency availability, ticker count, and trained ML artifacts.
    """
    return HealthResponse(
        status="ok",
        app_name=APP_NAME,
        tracked_tickers=len(STATIC_MAIN_MARKET_TICKERS),
        analysis_date=previous_saudi_trading_day().strftime("%Y-%m-%d"),
        database_path=str(DB_PATH),
        database_exists=DB_PATH.exists(),
        ml_artifacts=list_model_artifacts(),
        dependencies=_dependency_status(),
    )

@app.get("/api/improvements", response_model=List[ImprovementSuggestion], tags=["System"])
async def api_improvements():
    """
    Returns the next recommended improvements for the project.
    """
    return [ImprovementSuggestion(**item) for item in SCAN_RECOMMENDATIONS]

@app.post("/api/ml/train", response_model=MLTrainResponse, tags=["Machine Learning"])
async def api_train_ml_models(request: MLTrainRequest):
    """
    Trains Logistic Regression, Random Forest, and Gradient Boosting models on historical swing outcomes.
    """
    try:
        return train_swing_models(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/api/ml/predict/{ticker}", response_model=MLPredictionResponse, tags=["Machine Learning"])
async def api_predict_ml(ticker: str, model_name: str = "swing_success"):
    """
    Predicts the probability that the latest setup reaches the configured target before the stop.
    """
    try:
        return predict_latest(ticker, model_name=model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/scan", response_model=ScanResponse, tags=["Analysis"])
async def scan_market(
    limit: Optional[int] = None,
    source: str = "auto",
    ml_model: Optional[str] = None,
    ml_limit: int = 3,
):
    """
    Scans the TASI market for swing trading opportunities based on the strategy in GEMINI.md.
    """
    main_market_tickers = get_main_market_tickers()
    tickers_to_scan = main_market_tickers[:limit] if limit else main_market_tickers
    scanner = TasiScanner(tickers_to_scan, data_source=source)
    top_3, others, data_date, market_regime = scanner.scan_all()
    active_ml_model = ml_model or None
    if active_ml_model:
        top_3 = _apply_ml_overlay(top_3, active_ml_model, ml_limit)

    stats = scanner.last_scan_stats
    if stats["fresh_data_count"] == 0:
        market_overview = (
            f"لم يتم تقييم الفرص لأن مصدر البيانات لم يوفر أسعار إغلاق مكتملة لتاريخ {data_date}. "
            f"بيانات مكتملة: 0 من {len(tickers_to_scan)}، بيانات قديمة: {stats['stale_data_count']}، "
            f"بيانات مفقودة: {stats['missing_data_count']}."
        )
    else:
        market_overview = (
            f"تم فحص {len(tickers_to_scan)} سهم من السوق الرئيسية. مصدر البيانات: {scanner.data_source}. "
            f"بيانات مكتملة لتاريخ {data_date}: {stats['fresh_data_count']}. "
            f"تم العثور على {len(top_3) + len(others)} فرص. حالة السوق: {market_regime.status} ({market_regime.score}/100)."
        )
    save_scan_run(
        source=scanner.data_source,
        scanned_count=len(tickers_to_scan),
        data_date=data_date,
        top=top_3,
        others=others,
        market_regime=market_regime,
    )
    
    return ScanResponse(
        top_opportunities=top_3,
        other_candidates=others,
        market_overview=market_overview,
        data_date=data_date,
        market_regime=market_regime,
        ml_model_name=active_ml_model,
        **stats,
    )

@app.post("/scan-custom", response_model=ScanResponse, tags=["Analysis"])
async def scan_custom_tickers(
    tickers: List[str],
    source: str = "auto",
    ml_model: Optional[str] = None,
    ml_limit: int = 3,
):
    """
    Scans a custom list of TASI tickers. Tickers should follow the format 'XXXX.SR'.
    """
    scanner = TasiScanner(tickers, data_source=source)
    top_3, others, data_date, market_regime = scanner.scan_all()
    active_ml_model = ml_model or None
    if active_ml_model:
        top_3 = _apply_ml_overlay(top_3, active_ml_model, ml_limit)

    stats = scanner.last_scan_stats
    if stats["fresh_data_count"] == 0:
        market_overview = (
            f"لم يتم تقييم الفرص لأن مصدر البيانات لم يوفر أسعار إغلاق مكتملة لتاريخ {data_date}. "
            f"بيانات مكتملة: 0 من {len(tickers)}، بيانات قديمة: {stats['stale_data_count']}، "
            f"بيانات مفقودة: {stats['missing_data_count']}."
        )
    else:
        market_overview = (
            f"تم فحص {len(tickers)} سهم مخصص. مصدر البيانات: {scanner.data_source}. "
            f"بيانات مكتملة لتاريخ {data_date}: {stats['fresh_data_count']}. "
            f"تم العثور على {len(top_3) + len(others)} فرص. حالة السوق: {market_regime.status} ({market_regime.score}/100)."
        )
    save_scan_run(
        source=scanner.data_source,
        scanned_count=len(tickers),
        data_date=data_date,
        top=top_3,
        others=others,
        market_regime=market_regime,
    )
    
    return ScanResponse(
        top_opportunities=top_3,
        other_candidates=others,
        market_overview=market_overview,
        data_date=data_date,
        market_regime=market_regime,
        ml_model_name=active_ml_model,
        **stats,
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
