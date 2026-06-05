from pydantic import BaseModel, Field
from typing import List, Optional

class NextDayTradePlan(BaseModel):
    watch_stock: str
    entry_condition: str
    invalidation_condition: str
    target_plan: str
    gap_up_plan: str
    gap_down_plan: str
    risk_note: str

class StockAnalysis(BaseModel):
    stock_name: str
    ticker: str
    trend_status: str
    entry_price: float
    stop_loss: float
    target_price: float
    risk_reward_ratio: float
    score: int
    support_level: float
    resistance_level: float
    atr: float
    next_day_plan: NextDayTradePlan
    key_reasons: List[str]
    confidence_level: str
    setup_type: Optional[str] = None
    strategy_tags: List[str] = Field(default_factory=list)
    quality_warnings: List[str] = Field(default_factory=list)
    ml_success_probability: Optional[float] = None
    ml_model_signal: Optional[str] = None
    # Axis 2: professional swing-trading signals
    rs_rating: Optional[int] = None              # 1-99 percentile vs the universe
    relative_strength_pct: Optional[float] = None  # weighted out/under-performance vs index
    weekly_trend_aligned: Optional[bool] = None    # multi-timeframe confirmation
    vcp_detected: bool = False                     # volatility contraction pattern
    pocket_pivot: bool = False                     # institutional accumulation footprint
    obv_trend: Optional[str] = None                # OBV direction: صاعد/هابط/محايد
    up_down_volume_ratio: Optional[float] = None   # up-day vs down-day volume
    # Axis 3: trade-management plan
    trail_method: Optional[str] = None
    scale_out_plan: List[str] = Field(default_factory=list)
    earnings_in_horizon: Optional[bool] = None
    next_earnings_date: Optional[str] = None

class MarketRegime(BaseModel):
    status: str
    score: int
    data_date: str
    tasi_close: Optional[float] = None
    tasi_sma50: Optional[float] = None
    tasi_sma200: Optional[float] = None
    breadth_above_sma50_pct: Optional[float] = None
    recommendation: str
    reasons: List[str]

class ScanResponse(BaseModel):
    top_opportunities: List[StockAnalysis]
    other_candidates: List[StockAnalysis]
    market_overview: str
    data_date: str
    market_regime: Optional[MarketRegime] = None
    ml_model_name: Optional[str] = None
    fresh_data_count: int = 0
    stale_data_count: int = 0
    missing_data_count: int = 0
    applied_min_score: int = 82

class TradeSetupRequest(BaseModel):
    ticker: str
    entry_price: float
    stop_loss: float
    target_price: float

class EvaluationStep(BaseModel):
    title: str
    content: str
    status: str  # Positive, Negative, Neutral

class EvaluationResponse(BaseModel):
    stock_name: str
    ticker: str
    current_price: float
    score: int
    recommendation: str  # YES or NO
    steps: List[EvaluationStep]
    summary: str
    setup_quality: Optional[int] = None       # 0-100: quality of the stock as an opportunity
    price_quality: Optional[int] = None        # 0-100: quality of the user's entry/stop/target
    entry_deviation_pct: Optional[float] = None  # entry vs current market price
    net_risk_reward: Optional[float] = None      # R/R after costs
    blockers: List[str] = Field(default_factory=list)  # hard reasons to reject

class PositionSizeRequest(BaseModel):
    account_size: float = Field(gt=0)
    risk_percent: float = Field(gt=0, le=10)
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    max_position_value_percent: Optional[float] = Field(default=None, gt=0, le=100)

class PositionSizeResponse(BaseModel):
    account_size: float
    risk_percent: float
    risk_amount: float
    entry_price: float
    stop_loss: float
    risk_per_share: float
    shares: int
    position_value: float
    actual_risk: float
    position_value_percent: float
    warning: Optional[str] = None

class PortfolioPositionInput(BaseModel):
    ticker: str
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    shares: int = Field(gt=0)

class PortfolioRiskRequest(BaseModel):
    account_size: float = Field(gt=0)
    positions: List[PortfolioPositionInput]
    max_portfolio_risk_pct: Optional[float] = Field(default=None, gt=0, le=50)
    max_sector_exposure_pct: Optional[float] = Field(default=None, gt=0, le=100)
    max_open_positions: Optional[int] = Field(default=None, gt=0, le=100)

class PortfolioPositionRisk(BaseModel):
    ticker: str
    stock_name: str
    sector: str
    position_value: float
    weight_pct: float
    risk_amount: float
    risk_pct: float
    warning: Optional[str] = None

class SectorExposure(BaseModel):
    sector: str
    position_value: float
    exposure_pct: float
    position_count: int

class PortfolioRiskResponse(BaseModel):
    account_size: float
    total_position_value: float
    invested_pct: float
    cash_pct: float
    total_open_risk_amount: float
    total_open_risk_pct: float
    open_positions: int
    status: str  # سليم / تحذير / خطر
    positions: List[PortfolioPositionRisk]
    sector_exposures: List[SectorExposure]
    warnings: List[str] = Field(default_factory=list)

class BacktestTrade(BaseModel):
    ticker: str
    signal_date: str
    entry_date: str
    entry_price: float
    stop_loss: float
    target_price: float
    exit_date: str
    exit_price: float
    result_r: float  # net of costs
    gross_result_r: float = 0.0
    outcome: str

class BacktestSummary(BaseModel):
    ticker: str
    trades: int
    win_rate: float
    average_r: float  # net of costs
    gross_average_r: float = 0.0
    cost_per_trade_r: float = 0.0
    expectancy_r: float
    profit_factor: float
    max_drawdown_r: float
    sample: List[BacktestTrade]

class ScanHistoryItem(BaseModel):
    id: int
    created_at: str
    source: str
    scanned_count: int
    opportunities_count: int
    data_date: str
    market_status: Optional[str] = None
    market_score: Optional[int] = None

class RecommendationPerformanceItem(BaseModel):
    scan_id: int
    opportunity_id: int
    ticker: str
    stock_name: str
    setup_type: Optional[str] = None
    signal_date: str
    created_at: str
    entry_price: float
    stop_loss: float
    target_price: float
    current_price: Optional[float] = None
    latest_price_date: Optional[str] = None
    highest_price: Optional[float] = None
    lowest_price: Optional[float] = None
    entry_triggered: bool
    status: str
    days_elapsed: int
    unrealized_return_pct: Optional[float] = None
    max_favorable_pct: Optional[float] = None
    max_adverse_pct: Optional[float] = None
    result_r: Optional[float] = None
    notes: List[str] = Field(default_factory=list)

class RecommendationPerformanceResponse(BaseModel):
    summary: str
    total: int
    successful: int
    failed: int
    open: int
    not_triggered: int
    items: List[RecommendationPerformanceItem]

class StrategyGroupPerformance(BaseModel):
    name: str
    total: int
    closed: int
    successful: int
    failed: int
    win_rate: float
    average_r: float
    profit_factor: float
    expectancy_r: float

class StrategyPerformanceResponse(BaseModel):
    summary: str
    total_recommendations: int
    closed_trades: int
    successful: int
    failed: int
    open: int
    not_triggered: int
    win_rate: float
    average_r: float
    profit_factor: float
    expectancy_r: float
    best_trades: List[RecommendationPerformanceItem]
    worst_trades: List[RecommendationPerformanceItem]
    by_setup_type: List[StrategyGroupPerformance]

class MLTrainRequest(BaseModel):
    tickers: List[str]
    model_name: Optional[str] = "swing_success"
    horizon_days: int = Field(default=10, ge=3, le=30)
    target_return_pct: float = Field(default=5.0, gt=0, le=30)
    stop_loss_pct: float = Field(default=3.0, gt=0, le=20)
    setup_filter: bool = True
    min_roc_auc: float = Field(default=0.55, ge=0.5, le=0.9)
    min_precision_lift: float = Field(default=0.05, ge=0, le=0.5)

class MLModelMetric(BaseModel):
    model: str
    accuracy: float
    precision: float
    recall: float
    roc_auc: Optional[float] = None
    lift_over_baseline: Optional[float] = None

class MLTrainResponse(BaseModel):
    model_name: str
    best_model: str
    trained_rows: int
    test_rows: int
    positive_rate: float
    test_positive_rate: float
    is_usable: bool
    warning: Optional[str] = None
    feature_names: List[str]
    metrics: List[MLModelMetric]
    artifact_path: str

class MLPredictionResponse(BaseModel):
    ticker: str
    model_name: str
    best_model: str
    probability_success: float
    signal: str
    data_date: str
    feature_snapshot: dict

class HealthResponse(BaseModel):
    status: str
    app_name: str
    tracked_tickers: int
    analysis_date: str
    database_path: str
    database_exists: bool
    ml_artifacts: List[str]
    dependencies: dict

class ImprovementSuggestion(BaseModel):
    area: str
    priority: str
    title: str
    detail: str
