from pydantic import BaseModel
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

class ScanResponse(BaseModel):
    top_opportunities: List[StockAnalysis]
    other_candidates: List[StockAnalysis]
    market_overview: str
    data_date: str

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
