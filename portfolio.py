"""Portfolio-level risk controls.

Position sizing in isolation isn't enough: a book can be '1% per trade' yet
still be 8% total open risk concentrated in one sector of correlated names. This
aggregates open positions into total open risk, sector exposure, and crowding,
then flags breaches against configurable limits.
"""

from collections import defaultdict
from typing import List

from config import (
    MAX_PORTFOLIO_RISK_PCT,
    MAX_SECTOR_EXPOSURE_PCT,
    MAX_CORRELATED_POSITIONS,
    MAX_OPEN_POSITIONS,
)
from models import (
    PortfolioPositionRisk,
    PortfolioRiskRequest,
    PortfolioRiskResponse,
    SectorExposure,
)


def _ticker_meta(ticker: str) -> dict:
    from tickers import TASI_TICKERS_MAP, get_stock_display_name

    info = TASI_TICKERS_MAP.get(ticker, {})
    return {
        "name": info.get("name") or get_stock_display_name(ticker),
        "sector": info.get("sector", "غير محدد"),
    }


def analyze_portfolio_risk(request: PortfolioRiskRequest) -> PortfolioRiskResponse:
    account = request.account_size
    max_risk_pct = request.max_portfolio_risk_pct or MAX_PORTFOLIO_RISK_PCT
    max_sector_pct = request.max_sector_exposure_pct or MAX_SECTOR_EXPOSURE_PCT
    max_positions = request.max_open_positions or MAX_OPEN_POSITIONS

    position_rows: List[PortfolioPositionRisk] = []
    sector_value: dict = defaultdict(float)
    sector_count: dict = defaultdict(int)
    total_value = 0.0
    total_risk = 0.0

    for position in request.positions:
        meta = _ticker_meta(position.ticker)
        position_value = position.shares * position.entry_price
        risk_per_share = position.entry_price - position.stop_loss
        risk_amount = max(risk_per_share, 0) * position.shares

        total_value += position_value
        total_risk += risk_amount
        sector_value[meta["sector"]] += position_value
        sector_count[meta["sector"]] += 1

        position_warning = None
        if risk_per_share <= 0:
            position_warning = "وقف الخسارة عند/فوق سعر الدخول — لا حماية فعلية لرأس المال."

        position_rows.append(
            PortfolioPositionRisk(
                ticker=position.ticker,
                stock_name=meta["name"],
                sector=meta["sector"],
                position_value=round(position_value, 2),
                weight_pct=round((position_value / account) * 100, 2),
                risk_amount=round(risk_amount, 2),
                risk_pct=round((risk_amount / account) * 100, 2),
                warning=position_warning,
            )
        )

    sector_exposures = [
        SectorExposure(
            sector=sector,
            position_value=round(value, 2),
            exposure_pct=round((value / account) * 100, 2),
            position_count=sector_count[sector],
        )
        for sector, value in sorted(sector_value.items(), key=lambda pair: pair[1], reverse=True)
    ]

    total_risk_pct = round((total_risk / account) * 100, 2)
    invested_pct = round((total_value / account) * 100, 2)
    warnings: List[str] = []

    if total_risk_pct > max_risk_pct:
        warnings.append(
            f"إجمالي المخاطر المفتوحة {total_risk_pct}% يتجاوز الحد {max_risk_pct}%. "
            "قلّل عدد الصفقات أو شدّ أوقاف الخسارة قبل أي دخول جديد."
        )
    if len(request.positions) > max_positions:
        warnings.append(
            f"عدد المراكز المفتوحة {len(request.positions)} يتجاوز الحد {max_positions}؛ التركيز يصعّب المتابعة."
        )
    if invested_pct > 100:
        warnings.append(
            f"إجمالي قيمة المراكز {invested_pct}% من رأس المال — يبدو أنك تستخدم رافعة/هامش، انتبه للمخاطر."
        )
    for exposure in sector_exposures:
        if exposure.exposure_pct > max_sector_pct:
            warnings.append(
                f"تركّز قطاعي: {exposure.sector} يمثّل {exposure.exposure_pct}% من رأس المال "
                f"(الحد {max_sector_pct}%) عبر {exposure.position_count} مركز."
            )
        if exposure.position_count > MAX_CORRELATED_POSITIONS and exposure.sector != "غير محدد":
            warnings.append(
                f"مراكز مترابطة: {exposure.position_count} مراكز في قطاع {exposure.sector} "
                "تتحرك غالباً معاً، فاعتبرها تعرضاً واحداً عند حساب المخاطر."
            )

    if not warnings:
        status = "سليم"
    elif total_risk_pct > max_risk_pct or invested_pct > 100:
        status = "خطر"
    else:
        status = "تحذير"

    return PortfolioRiskResponse(
        account_size=round(account, 2),
        total_position_value=round(total_value, 2),
        invested_pct=invested_pct,
        cash_pct=round(100 - invested_pct, 2),
        total_open_risk_amount=round(total_risk, 2),
        total_open_risk_pct=total_risk_pct,
        open_positions=len(request.positions),
        status=status,
        positions=position_rows,
        sector_exposures=sector_exposures,
        warnings=warnings,
    )
