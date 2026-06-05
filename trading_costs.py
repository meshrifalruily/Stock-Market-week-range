"""Shared trading-cost model so backtests and recommendation tracking report
net R after commission and slippage instead of optimistic gross numbers.

The convention: a long entry fills slightly worse (slips up) and pays
commission; the exit fills slightly worse (slips down) and pays commission.
Initial risk stays the *planned* (entry - stop) distance, so net R answers the
practical question: "after costs, how much of my planned risk did I actually
make or lose?"
"""

from config import COMMISSION_PCT, SLIPPAGE_PCT


def net_pnl_per_share(
    entry_price: float,
    exit_price: float,
    *,
    commission_pct: float = COMMISSION_PCT,
    slippage_pct: float = SLIPPAGE_PCT,
) -> float:
    """Net profit/loss per share for a long round trip after costs."""
    commission = commission_pct / 100
    slippage = slippage_pct / 100

    entry_fill = entry_price * (1 + slippage)      # buy slips up
    exit_fill = exit_price * (1 - slippage)        # sell slips down
    buy_cost = entry_fill * (1 + commission)       # commission on the buy
    sell_proceeds = exit_fill * (1 - commission)   # commission on the sell
    return sell_proceeds - buy_cost


def round_trip_cost_per_share(
    entry_price: float,
    exit_price: float,
    *,
    commission_pct: float = COMMISSION_PCT,
    slippage_pct: float = SLIPPAGE_PCT,
) -> float:
    """Total per-share drag (commission + slippage, both sides). Always >= 0."""
    gross = exit_price - entry_price
    net = net_pnl_per_share(
        entry_price,
        exit_price,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
    )
    return gross - net


def net_result_r(
    entry_price: float,
    exit_price: float,
    initial_risk: float,
    *,
    commission_pct: float = COMMISSION_PCT,
    slippage_pct: float = SLIPPAGE_PCT,
) -> float:
    """Net R multiple after costs, measured against the planned initial risk."""
    if initial_risk <= 0:
        return 0.0
    net = net_pnl_per_share(
        entry_price,
        exit_price,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
    )
    return net / initial_risk


def gross_result_r(entry_price: float, exit_price: float, initial_risk: float) -> float:
    """Gross R multiple before costs (for transparency alongside net)."""
    if initial_risk <= 0:
        return 0.0
    return (exit_price - entry_price) / initial_risk
