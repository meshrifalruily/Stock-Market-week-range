from pathlib import Path


APP_NAME = "TASI Swing Trader"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8123
DEFAULT_DATA_SOURCE = "auto"
DEFAULT_ML_MODEL = "swing_success"
PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "trading_app.db"
ML_ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"

# --- Trading costs (Tadawul) ---
# Regulatory commission cap is ~0.155% per side; slippage is an estimate for
# market entries/exits and gap fills. Both are applied per side in backtests
# and recommendation tracking so reported R is net, not optimistic.
COMMISSION_PCT = 0.155
SLIPPAGE_PCT = 0.10

# --- Dynamic opportunity thresholds by market regime ---
# A weak broad market raises the bar (fewer, higher-quality setups); a strong
# market lowers it slightly. Tied to MarketRegime.score (0-100) in the scanner.
BASE_MIN_SCORE = 82
STRONG_MARKET_MIN_SCORE = 80
WEAK_MARKET_MIN_SCORE = 90
STRONG_MARKET_SCORE = 70
WEAK_MARKET_SCORE = 45
# Cap on candidates surfaced when breadth is weak.
WEAK_MARKET_MAX_RESULTS = 3

# --- Portfolio-level risk limits ---
MAX_PORTFOLIO_RISK_PCT = 6.0
MAX_SECTOR_EXPOSURE_PCT = 25.0
MAX_CORRELATED_POSITIONS = 2
MAX_OPEN_POSITIONS = 8

# --- Relative strength (vs TASI index) ---
# Weighted lookback (trading days ≈ 3/6/9/12 months) and the minimum percentile
# rank a setup must reach. Minervini-style: avoid the weakest names even if their
# own trend looks fine. Only enforced when index data is available.
RS_LOOKBACK_PERIODS = (63, 126, 189, 252)
RS_LOOKBACK_WEIGHTS = (0.40, 0.20, 0.20, 0.20)
RS_MIN_RATING = 30

# --- Daily price cache ---
PRICE_CACHE_ENABLED = True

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
