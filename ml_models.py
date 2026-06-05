import os
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "tasi_numba_cache"))

import pandas_ta as ta
from market_calendar import filter_to_analysis_date
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models import MLModelMetric, MLPredictionResponse, MLTrainRequest, MLTrainResponse


ARTIFACT_DIR = Path(__file__).with_name("ml_artifacts")
FEATURE_NAMES = [
    "return_5d",
    "return_20d",
    "return_60d",
    "distance_sma20",
    "distance_sma50",
    "distance_sma150",
    "distance_sma200",
    "sma20_above_sma50",
    "sma50_above_sma150",
    "sma150_above_sma200",
    "close_above_sma50",
    "close_above_sma200",
    "rsi",
    "macd_hist",
    "volume_ratio",
    "atr_pct",
    "range_pct",
    "pct_from_52w_high",
    "pct_above_52w_low",
    "relative_strength_20d",
    "relative_strength_60d",
]


def _artifact_path(model_name: str) -> Path:
    safe_name = "".join(ch for ch in model_name if ch.isalnum() or ch in {"_", "-"}).strip()
    return ARTIFACT_DIR / f"{safe_name or 'swing_success'}.joblib"


def list_model_artifacts() -> list[str]:
    if not ARTIFACT_DIR.exists():
        return []
    return sorted(path.stem for path in ARTIFACT_DIR.glob("*.joblib"))


def _flatten(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = filter_to_analysis_date(data)
    return data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def _build_features(data: pd.DataFrame, market_data: pd.DataFrame | None = None) -> pd.DataFrame:
    df = _flatten(data).copy()
    if df.empty:
        return df

    df["SMA20"] = ta.sma(df["Close"], length=20)
    df["SMA50"] = ta.sma(df["Close"], length=50)
    df["SMA150"] = ta.sma(df["Close"], length=150)
    df["SMA200"] = ta.sma(df["Close"], length=200)
    df["RSI"] = ta.rsi(df["Close"], length=14)
    df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    df["VolAvg20"] = ta.sma(df["Volume"], length=20)
    macd = ta.macd(df["Close"])
    if macd is not None:
        df = pd.concat([df, macd], axis=1)

    features = pd.DataFrame(index=df.index)
    features["return_5d"] = df["Close"].pct_change(5) * 100
    features["return_20d"] = df["Close"].pct_change(20) * 100
    features["return_60d"] = df["Close"].pct_change(60) * 100
    features["distance_sma20"] = ((df["Close"] - df["SMA20"]) / df["SMA20"]) * 100
    features["distance_sma50"] = ((df["Close"] - df["SMA50"]) / df["SMA50"]) * 100
    features["distance_sma150"] = ((df["Close"] - df["SMA150"]) / df["SMA150"]) * 100
    features["distance_sma200"] = ((df["Close"] - df["SMA200"]) / df["SMA200"]) * 100
    features["sma20_above_sma50"] = (df["SMA20"] > df["SMA50"]).astype(int)
    features["sma50_above_sma150"] = (df["SMA50"] > df["SMA150"]).astype(int)
    features["sma150_above_sma200"] = (df["SMA150"] > df["SMA200"]).astype(int)
    features["close_above_sma50"] = (df["Close"] > df["SMA50"]).astype(int)
    features["close_above_sma200"] = (df["Close"] > df["SMA200"]).astype(int)
    features["rsi"] = df["RSI"]
    features["macd_hist"] = df.get("MACDh_12_26_9", 0)
    features["volume_ratio"] = df["Volume"] / df["VolAvg20"]
    features["atr_pct"] = (df["ATR"] / df["Close"]) * 100
    features["range_pct"] = ((df["High"] - df["Low"]) / df["Close"]) * 100
    high_52w = df["High"].rolling(252).max()
    low_52w = df["Low"].rolling(252).min()
    features["pct_from_52w_high"] = ((df["Close"] - high_52w) / high_52w) * 100
    features["pct_above_52w_low"] = ((df["Close"] - low_52w) / low_52w) * 100

    if market_data is not None and not market_data.empty:
        market = _flatten(market_data).reindex(df.index).ffill()
        market_return_20d = market["Close"].pct_change(20) * 100
        market_return_60d = market["Close"].pct_change(60) * 100
        features["relative_strength_20d"] = features["return_20d"] - market_return_20d
        features["relative_strength_60d"] = features["return_60d"] - market_return_60d
    else:
        features["relative_strength_20d"] = 0
        features["relative_strength_60d"] = 0

    return features.replace([np.inf, -np.inf], np.nan).clip(lower=-200, upper=500)


def _setup_mask(features: pd.DataFrame) -> pd.Series:
    return (
        (features["close_above_sma50"] == 1)
        & (features["close_above_sma200"] == 1)
        & (features["sma20_above_sma50"] == 1)
        & (features["sma50_above_sma150"] == 1)
        & (features["rsi"].between(35, 70))
        & (features["volume_ratio"] >= 0.8)
        & (features["pct_from_52w_high"] >= -30)
    )


def _build_labels(
    data: pd.DataFrame,
    horizon_days: int,
    target_return_pct: float,
    stop_loss_pct: float,
) -> pd.Series:
    df = _flatten(data)
    labels = []
    indexes = []

    for index in range(0, len(df) - horizon_days):
        close = float(df.iloc[index]["Close"])
        target = close * (1 + target_return_pct / 100)
        stop = close * (1 - stop_loss_pct / 100)
        future = df.iloc[index + 1 : index + horizon_days + 1]
        label = 0

        for _, row in future.iterrows():
            if float(row["Low"]) <= stop:
                label = 0
                break
            if float(row["High"]) >= target:
                label = 1
                break

        labels.append(label)
        indexes.append(df.index[index])

    return pd.Series(labels, index=indexes, name="target")


def _ticker_dataset(ticker: str, request: MLTrainRequest, market_data: pd.DataFrame) -> pd.DataFrame:
    data = yf.download(ticker, period="5y", interval="1d", progress=False, repair=True)
    data = _flatten(data)
    if data.empty or len(data) < 280:
        return pd.DataFrame()

    features = _build_features(data, market_data=market_data)
    labels = _build_labels(
        data,
        horizon_days=request.horizon_days,
        target_return_pct=request.target_return_pct,
        stop_loss_pct=request.stop_loss_pct,
    )
    dataset = features.join(labels, how="inner")
    dataset["ticker"] = ticker
    dataset = dataset.dropna(subset=FEATURE_NAMES + ["target"])
    if request.setup_filter:
        dataset = dataset[_setup_mask(dataset)]
    return dataset


def _score_model(name: str, model, x_test, y_test, baseline_rate: float) -> MLModelMetric:
    predictions = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else None
    roc_auc = None
    if probability is not None and len(set(y_test)) > 1:
        roc_auc = round(float(roc_auc_score(y_test, probability)), 3)

    return MLModelMetric(
        model=name,
        accuracy=round(float(accuracy_score(y_test, predictions)), 3),
        precision=round(float(precision_score(y_test, predictions, zero_division=0)), 3),
        recall=round(float(recall_score(y_test, predictions, zero_division=0)), 3),
        roc_auc=roc_auc,
        lift_over_baseline=round(float(precision_score(y_test, predictions, zero_division=0) - baseline_rate), 3),
    )


def train_swing_models(request: MLTrainRequest) -> MLTrainResponse:
    market_data = yf.download("^TASI.SR", period="5y", interval="1d", progress=False, repair=True)
    market_data = _flatten(market_data)
    datasets = [_ticker_dataset(ticker, request, market_data) for ticker in request.tickers]
    usable_frames = [frame for frame in datasets if not frame.empty]
    if not usable_frames:
        raise ValueError("لا توجد بيانات تاريخية قابلة للتدريب. تحقق من الاتصال أو وسّع قائمة الأسهم.")

    dataset = pd.concat(usable_frames, axis=0).sort_index()
    if dataset.empty or len(dataset) < 120:
        raise ValueError("لا توجد بيانات تاريخية كافية لتدريب النماذج.")
    if dataset["target"].nunique() < 2:
        raise ValueError("بيانات التدريب تحتوي على فئة واحدة فقط؛ زد عدد الأسهم أو غيّر شروط الهدف/الوقف.")

    # Time-ordered split with purge + embargo (López de Prado). Each label looks
    # `horizon_days` trading days ahead, so rows near the split share future
    # candles. Without a gap, that overlap leaks the test period into training
    # and inflates ROC-AUC. We split on the date axis, drop training rows whose
    # label window reaches into the test side (purge), and skip an embargo band
    # right after the split. Calendar cushion ~2x the horizon covers the
    # Fri/Sat Saudi weekend and holidays between trading days.
    unique_dates = pd.DatetimeIndex(dataset.index.unique()).sort_values()
    split_date = unique_dates[int(len(unique_dates) * 0.75)]
    purge_gap = pd.Timedelta(days=request.horizon_days * 2)
    embargo_gap = pd.Timedelta(days=request.horizon_days)

    train = dataset[dataset.index <= (split_date - purge_gap)]
    test = dataset[dataset.index >= (split_date + embargo_gap)]
    if len(train) < 80 or len(test) < 30:
        raise ValueError(
            "بعد تطبيق فجوة منع التسرب (purge/embargo) لم تبقَ بيانات كافية. "
            "وسّع قائمة الأسهم أو قلّل أفق الصفقة (horizon_days)."
        )
    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise ValueError(
            "بعد التقسيم الزمني أصبحت إحدى المجموعتين بفئة واحدة؛ زد عدد الأسهم أو غيّر شروط الهدف/الوقف."
        )

    x_train = train[FEATURE_NAMES]
    y_train = train["target"].astype(int)
    x_test = test[FEATURE_NAMES]
    y_test = test["target"].astype(int)
    test_positive_rate = float(y_test.mean())

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=7,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    metrics = []
    for model_name, model in candidates.items():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            model.fit(x_train, y_train)
            metrics.append(_score_model(model_name, model, x_test, y_test, test_positive_rate))

    best_metric = max(metrics, key=lambda item: item.roc_auc if item.roc_auc is not None else item.accuracy)
    best_model = candidates[best_metric.model]
    best_auc = best_metric.roc_auc or 0

    # Calibrate the chosen model so a reported 70% actually hits ~70% of the time.
    # Raw RF/GB scores are not probabilities. Sigmoid (Platt) is robust on smaller
    # samples; TimeSeriesSplit keeps the calibration folds time-ordered (no leak).
    calibrated_model = None
    try:
        positives = int(y_train.sum())
        n_splits = min(3, max(2, positives // 10))
        calibrated_model = CalibratedClassifierCV(
            clone(candidates[best_metric.model]),
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=n_splits),
        )
        calibrated_model.fit(x_train, y_train)
    except Exception as exc:
        print(f"Probability calibration failed, using raw model: {exc}")
        calibrated_model = None
    best_lift = best_metric.lift_over_baseline or 0
    is_usable = best_auc >= request.min_roc_auc and best_lift >= request.min_precision_lift
    warning = None
    if not is_usable:
        warning = (
            f"النموذج غير صالح للاعتماد: أفضل ROC AUC = {best_auc:.3f} ورفع الدقة فوق الأساس = {best_lift:.3f}. "
            "استخدمه للمراجعة فقط أو زد عدد الأسهم/البيانات وحسّن شروط الاستراتيجية."
        )

    ARTIFACT_DIR.mkdir(exist_ok=True)
    artifact = {
        "model_name": request.model_name,
        "best_model": best_metric.model,
        "models": candidates,
        "calibrated_model": calibrated_model,
        "feature_names": FEATURE_NAMES,
        "horizon_days": request.horizon_days,
        "target_return_pct": request.target_return_pct,
        "stop_loss_pct": request.stop_loss_pct,
        "setup_filter": request.setup_filter,
        "is_usable": is_usable,
        "warning": warning,
    }
    artifact_path = _artifact_path(request.model_name or "swing_success")
    joblib.dump(artifact, artifact_path)

    return MLTrainResponse(
        model_name=request.model_name or "swing_success",
        best_model=best_metric.model,
        trained_rows=len(train),
        test_rows=len(test),
        positive_rate=round(float(dataset["target"].mean() * 100), 2),
        test_positive_rate=round(test_positive_rate * 100, 2),
        is_usable=is_usable,
        warning=warning,
        feature_names=FEATURE_NAMES,
        metrics=metrics,
        artifact_path=str(artifact_path),
    )


def predict_latest(ticker: str, model_name: str = "swing_success") -> MLPredictionResponse:
    artifact_path = _artifact_path(model_name)
    if not artifact_path.exists():
        raise FileNotFoundError("لم يتم تدريب النموذج بعد. شغّل /api/ml/train أولاً.")

    artifact = joblib.load(artifact_path)
    if not artifact.get("is_usable", False):
        warning = artifact.get("warning") or "النموذج محفوظ لكنه لم يجتز حد الجودة."
        raise ValueError(warning)
    data = yf.download(ticker, period="1y", interval="1d", progress=False, repair=True)
    market_data = yf.download("^TASI.SR", period="1y", interval="1d", progress=False, repair=True)
    features = _build_features(data, market_data=market_data).dropna(subset=artifact["feature_names"])
    if features.empty:
        raise ValueError("لا توجد بيانات كافية لحساب خصائص التوقع.")

    latest = features.iloc[[-1]]
    if artifact.get("setup_filter", False) and not bool(_setup_mask(latest).iloc[0]):
        raise ValueError("السهم لا يطابق فلتر الإعداد الفني المستخدم في تدريب النموذج.")
    best_model_name = artifact["best_model"]
    # Prefer the calibrated model so the surfaced probability is decision-grade.
    model = artifact.get("calibrated_model") or artifact["models"][best_model_name]
    probability = float(model.predict_proba(latest[artifact["feature_names"]])[:, 1][0])

    if probability >= 0.65:
        signal = "قوي"
    elif probability >= 0.55:
        signal = "متوسط"
    else:
        signal = "ضعيف"

    return MLPredictionResponse(
        ticker=ticker,
        model_name=artifact["model_name"],
        best_model=best_model_name,
        probability_success=round(probability * 100, 2),
        signal=signal,
        data_date=latest.index[-1].strftime("%Y-%m-%d"),
        feature_snapshot={name: round(float(latest.iloc[0][name]), 4) for name in artifact["feature_names"]},
    )
