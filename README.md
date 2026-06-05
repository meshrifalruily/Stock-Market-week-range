# TASI Swing Trader

FastAPI app for scanning Saudi market swing-trading opportunities. It combines:

- Daily OHLCV data from Yahoo Finance / Investing fallback.
- Technical filters: SMA20/SMA50, RSI, MACD, ATR, volume, support/resistance.
- Market regime scoring for TASI and market breadth.
- Risk sizing from account value, entry, and stop loss.
- SQLite scan history.
- Optional ML scoring using Logistic Regression, Random Forest, and Gradient Boosting.

## Run

```bash
uvicorn main:app --host 127.0.0.1 --port 8123
```

Open:

```text
http://127.0.0.1:8123
```

## Key Endpoints

```text
GET  /scan
POST /scan-custom
POST /api/position-size
GET  /api/backtest/{ticker}
POST /api/ml/train
GET  /api/ml/predict/{ticker}
GET  /api/scan-history
GET  /api/recommendations/performance
GET  /api/strategy/performance
GET  /api/health
GET  /api/improvements
```

## Optional ML Overlay

Train a model:

```bash
curl -X POST http://127.0.0.1:8123/api/ml/train \
  -H 'Content-Type: application/json' \
  -d '{"tickers":["1120.SR","2222.SR"],"model_name":"swing_success"}'
```

Scan with ML probabilities on the top candidates:

```text
/scan?ml_model=swing_success&ml_limit=3
```

The ML layer now has quality gates. A saved model is rejected for prediction when validation is weak, even if training completed. In practice, train on a broad list of liquid tickers instead of two or three symbols.

Useful training fields:

```json
{
  "setup_filter": true,
  "min_roc_auc": 0.55,
  "min_precision_lift": 0.05
}
```

## Current Best Next Improvements

- Move inline HTML from `main.py` into templates/static assets.
- Cache daily OHLCV after market close for repeatable scans.
- Add portfolio-level exposure rules.
- Add walk-forward ML validation and probability calibration.
- Add 15m/30m intraday timing while keeping daily/4h as context.

## Current Production Filters

The scanner now favors fewer, higher-quality opportunities:

- Daily scans use the last completed Saudi trading day, never the current calendar day.
- Friday and Saturday are skipped, so Sunday scans are based on Thursday's close.
- Price must be above SMA50 and SMA200.
- RSI must be between 38 and 68.
- Volume must be at least 1.2x the 20-day average.
- Daily turnover must be at least 5M SAR and average turnover at least 4M SAR.
- ATR% must be below 5.5%.
- Close must be in the upper 45% of the daily candle range.
- Setup must be a pullback, breakout, or strong continuation.
- Risk/reward must be at least 1.7 without artificially lifting the target.
