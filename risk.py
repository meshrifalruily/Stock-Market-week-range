from models import PositionSizeRequest, PositionSizeResponse


def calculate_position_size(request: PositionSizeRequest) -> PositionSizeResponse:
    risk_per_share = round(request.entry_price - request.stop_loss, 4)
    if risk_per_share <= 0:
        return PositionSizeResponse(
            account_size=request.account_size,
            risk_percent=request.risk_percent,
            risk_amount=0,
            entry_price=request.entry_price,
            stop_loss=request.stop_loss,
            risk_per_share=risk_per_share,
            shares=0,
            position_value=0,
            actual_risk=0,
            position_value_percent=0,
            warning="وقف الخسارة يجب أن يكون أقل من سعر الدخول.",
        )

    risk_amount = request.account_size * (request.risk_percent / 100)
    shares = int(risk_amount // risk_per_share)
    warning = None

    if request.max_position_value_percent:
        max_position_value = request.account_size * (request.max_position_value_percent / 100)
        shares = min(shares, int(max_position_value // request.entry_price))

    position_value = round(shares * request.entry_price, 2)
    actual_risk = round(shares * risk_per_share, 2)
    position_value_percent = round((position_value / request.account_size) * 100, 2)

    if shares <= 0:
        warning = "حجم رأس المال أو نسبة المخاطرة لا تسمح بشراء سهم واحد ضمن الخطة."
    elif request.max_position_value_percent and actual_risk < risk_amount * 0.8:
        warning = "تم تقليل حجم الصفقة بسبب حد التعرض الأقصى."

    return PositionSizeResponse(
        account_size=round(request.account_size, 2),
        risk_percent=round(request.risk_percent, 2),
        risk_amount=round(risk_amount, 2),
        entry_price=round(request.entry_price, 2),
        stop_loss=round(request.stop_loss, 2),
        risk_per_share=round(risk_per_share, 2),
        shares=shares,
        position_value=position_value,
        actual_risk=actual_risk,
        position_value_percent=position_value_percent,
        warning=warning,
    )
