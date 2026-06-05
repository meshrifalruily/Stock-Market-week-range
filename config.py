from pathlib import Path


APP_NAME = "TASI Swing Trader"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8123
DEFAULT_DATA_SOURCE = "auto"
DEFAULT_ML_MODEL = "swing_success"
PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "trading_app.db"
ML_ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"

SCAN_RECOMMENDATIONS = [
    {
        "area": "Architecture",
        "priority": "High",
        "title": "Split the HTML UI out of main.py",
        "detail": "Move dashboard and evaluation pages into templates/static files so API orchestration stays small and testable.",
    },
    {
        "area": "Data",
        "priority": "High",
        "title": "Cache market data after close",
        "detail": "Persist daily OHLCV snapshots and reuse them during scans to reduce rate-limit failures and make backtests reproducible.",
    },
    {
        "area": "Trading",
        "priority": "High",
        "title": "Add portfolio-level risk controls",
        "detail": "Limit total open risk, per-sector exposure, correlated positions, and weekly drawdown before allowing new entries.",
    },
    {
        "area": "ML",
        "priority": "Medium",
        "title": "Calibrate model probabilities",
        "detail": "Add probability calibration and walk-forward validation before treating model probabilities as decision-grade.",
    },
    {
        "area": "Intraday",
        "priority": "Medium",
        "title": "Add 15m/30m entry timing",
        "detail": "Use daily/4h for trend context and 15m/30m for entry timing, VWAP, and intraday invalidation.",
    },
]
