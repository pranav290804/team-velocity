"""
=============================================================================
SOFT SIGNAL AGENT — ML Pricing Model  (XGBoost)
=============================================================================
Architecture
────────────
  TRAINING  (offline, runs once):
    Input  → Pure APIQ / internal flight data  (apiq_mock_data.csv)
    Target → optimal_base_price  (what a revenue manager would set from
                                   internal signals alone)
    Model  → XGBoost regressor learns the APIQ pricing function

  INFERENCE  (online, called by the Actuator each time the Scout fires):
    Step 1 → Load the saved model; feed the live APIQ snapshot for a flight
             → get  base_price  (what APIQ should charge without any event)
    Step 2 → Receive the Scout's live Impact Vector (event_score, venue_cap,
             sentiment_score, event_type, days_to_event)
    Step 3 → Compute event_multiplier from the Scout data alone
    Step 4 → final_price = base_price × event_multiplier
    Step 5 → Return the price delta and the recommended APIQ action

SCOUT IMPACT VECTOR (live input at inference — NOT in the CSV):
  {
    "event_name"      : str    – e.g. "Taylor Swift Eras Tour – London"
    "event_type"      : str    – Concert / Sports / Festival / Conference
    "event_score"     : float  – 1–10  (LLM-assigned hype score)
    "venue_capacity"  : int    – physical venue size
    "sentiment_score" : float  – 0.0–1.0  (social-media virality)
    "days_to_event"   : int    – how many days until the event
  }
=============================================================================
"""

import os
import math
import warnings
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler, OneHotEncoder
from sklearn.compose         import ColumnTransformer

warnings.filterwarnings("ignore")

DATA_PATH  = "apiq_mock_data.csv"
MODEL_PATH = "pricing_model.pkl"

# ═════════════════════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING  (APIQ-only features)
# ═════════════════════════════════════════════════════════════════════════════

# All features the model trains on — strictly internal / APIQ data
NUMERIC_FEATURES = [
    "apiq_current_price",
    "load_factor",
    "seats_remaining_pct",
    "days_to_departure",
    "base_route_price",
    "competitor_price",
    "demand_trend",
    "total_seats",
    "seats_sold",
    "is_weekend_flight",
    "is_holiday_adjacent",
    # engineered
    "price_vs_competitor",
    "competitor_ratio",
    "urgency_score",
    "log_base_route_price",
]

CATEGORICAL_FEATURES = [
    "seat_class",
    "dtd_bucket",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns.  Works on both the training CSV and a single-row
    inference DataFrame — keeps the two in perfect sync."""
    df = df.copy()

    df["price_vs_competitor"]  = df["apiq_current_price"] - df["competitor_price"]
    df["competitor_ratio"]     = df["apiq_current_price"] / df["competitor_price"].replace(0, 1)
    df["urgency_score"]        = df["demand_trend"] / df["days_to_departure"].replace(0, 1)
    df["log_base_route_price"] = np.log1p(df["base_route_price"])

    df["dtd_bucket"] = pd.cut(
        df["days_to_departure"],
        bins=[0, 7, 14, 30, 60, 90, 180, 9999],
        labels=["0-7", "8-14", "15-30", "31-60", "61-90", "91-180", "181+"],
    ).astype(str)

    return df


def load_and_engineer(path: str):
    df = pd.read_csv(path)
    print(f"✅  Loaded {len(df):,} rows × {df.shape[1]} columns from '{path}'")

    df = engineer_features(df)

    y = df["optimal_base_price"]
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    print(f"📐  Feature matrix : {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"    Numeric ({len(NUMERIC_FEATURES)}) + Categorical ({len(CATEGORICAL_FEATURES)})")
    return X, y, df


# ═════════════════════════════════════════════════════════════════════════════
# 2. SKLEARN PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(),                                     NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


# ═════════════════════════════════════════════════════════════════════════════
# 3. TRAIN & EVALUATE
# ═════════════════════════════════════════════════════════════════════════════

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    xgb_model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0,
    )

    pipe = build_pipeline(xgb_model)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = mean_squared_error(y_test, preds) ** 0.5
    r2    = r2_score(y_test, preds)
    mape  = np.mean(np.abs((y_test - preds) / y_test.replace(0, 1))) * 100

    print("\n" + "=" * 70)
    print("  XGBOOST MODEL  —  Test Set Performance  (20 % held-out)")
    print("  Target: optimal_base_price  |  APIQ internal data only")
    print("=" * 70)
    print(f"  MAE   : ${mae:>8.2f}")
    print(f"  RMSE  : ${rmse:>8.2f}")
    print(f"  R²    :  {r2:.4f}")
    print(f"  MAPE  :  {mape:.2f}%")

    return pipe, preds, X_test, y_test


def cross_validate_xgboost(X, y):
    print(f"\n{'=' * 70}")
    print(f"  5-FOLD CROSS VALIDATION — XGBoost")
    print(f"{'=' * 70}")

    pipe = build_pipeline(xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=6, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, verbosity=0,
    ))
    scores = cross_val_score(pipe, X, y, cv=5, scoring="r2", n_jobs=-1)
    print(f"  R² per fold : {np.round(scores, 4)}")
    print(f"  Mean R²     : {scores.mean():.4f} ± {scores.std():.4f}")


def save_model(pipeline, path: str = MODEL_PATH):
    joblib.dump(pipeline, path)
    print(f"\n💾  Model saved  →  '{path}'")


# ═════════════════════════════════════════════════════════════════════════════
# 4. EVENT MULTIPLIER  (pure Scout data — no ML needed here)
#    This is the deterministic formula that converts the LLM Scout's
#    Impact Vector into a price multiplier ON TOP of the ML base price.
# ═════════════════════════════════════════════════════════════════════════════

def compute_event_multiplier(scout: dict, load_factor: float) -> float:
    """
    Derive the event price multiplier solely from the Scout's output.

    Design philosophy — realistic airline revenue management:
      • Multiplier is built ADDITIVELY as a % uplift on top of 1.0
      • Each component has its own cap so they can't stack explosively
      • Hard ceiling per event type mirrors real RM policy limits
      • Early window + low load = push price up (more seats to monetise)
      • Near-full flight + close to departure = hold, don't spike
        (last-minute business travellers are price-sensitive)

    Parameters
    ----------
    scout : dict  — live Impact Vector from the LLM Scout / Validator
        Keys: event_score (1-10), venue_capacity (int),
              sentiment_score (0-1), days_to_event (int), event_type (str)
    load_factor : float — current seat fill  (from APIQ snapshot)

    Returns
    -------
    float — multiplier  ≥ 1.0  (e.g. 1.35 means +35 % above ML base price)
    """
    score      = float(scout.get("event_score",     0))
    sentiment  = float(scout.get("sentiment_score", 0))
    venue      = int(scout.get("venue_capacity",    0))
    dte        = int(scout.get("days_to_event",     30))
    event_type = str(scout.get("event_type",        "Other")).lower()

    if score == 0:
        return 1.0   # no event → no change

    # ── 1. Hype uplift — capped at +25 % ─────────────────────────────────────
    # score 10 + sentiment 1.0  →  +25 %
    # score  5 + sentiment 0.5  →  ~+6 %
    hype_uplift = min((score / 10) * sentiment * 0.25, 0.25)

    # ── 2. Scarcity uplift — capped at +20 % ─────────────────────────────────
    # Counter-intuitive: low load early = room to push price hard.
    # High load near departure = be conservative (don't lose last seats).
    if   load_factor >= 0.90: scarcity_uplift = 0.05   # near-full → small nudge
    elif load_factor >= 0.75: scarcity_uplift = 0.10
    elif load_factor >= 0.50: scarcity_uplift = 0.15
    else:                     scarcity_uplift = 0.20   # lots of seats → push

    # ── 3. Time-window adjustment — additive ±10 % ───────────────────────────
    # Far out: aggressive (early birds will pay)
    # Very close: conservative (travellers expect last-minute deals OR are
    #             business flyers who won't tolerate gouging)
    if   dte > 60:  time_adj =  0.10
    elif dte > 30:  time_adj =  0.05
    elif dte > 14:  time_adj =  0.00
    elif dte >  7:  time_adj = -0.03
    else:           time_adj = -0.08   # ≤7 days → protect last seats

    # ── 4. Venue scale — tiny log bonus, capped at +5 % ──────────────────────
    # Bigger venue = wider travel catchment = slightly more demand pressure
    venue_adj = min(math.log10(max(venue, 1)) / 100, 0.05)

    # ── 5. Raw uplift (additive, not multiplicative) ──────────────────────────
    total_uplift = hype_uplift + scarcity_uplift + time_adj + venue_adj

    # ── 6. Per-event-type ceiling (real RM policy limits) ────────────────────
    #   Concert/Festival : up to +55 % — high leisure demand, elastic
    #   Sports           : up to +45 % — mixed leisure/corporate
    #   Conference       : up to +20 % — corporate buyers, price-sensitive
    #   Other            : up to +30 %
    type_caps = {
        "concert":    0.55,
        "festival":   0.55,
        "sports":     0.45,
        "conference": 0.20,
    }
    cap = type_caps.get(event_type, 0.30)
    total_uplift = min(total_uplift, cap)

    multiplier = 1.0 + max(total_uplift, 0.0)
    return round(multiplier, 4)


# ═════════════════════════════════════════════════════════════════════════════
# 5. INFERENCE ENTRY POINT
#    Called by the Actuator every time the Scout detects a new signal.
# ═════════════════════════════════════════════════════════════════════════════

def predict_with_scout(pipeline, apiq_snapshot: dict, scout_vector: dict) -> dict:
    """
    Full inference pipeline.

    Parameters
    ----------
    pipeline      : trained sklearn Pipeline  (loaded from pricing_model.pkl)
    apiq_snapshot : dict — live flight row from the APIQ engine
        Required keys: apiq_current_price, load_factor, seats_remaining_pct,
                       days_to_departure, base_route_price, competitor_price,
                       demand_trend, total_seats, seats_sold,
                       is_weekend_flight, is_holiday_adjacent, seat_class
    scout_vector  : dict — Impact Vector from the LLM Scout / Validator
        Required keys: event_name, event_type, event_score,
                       venue_capacity, sentiment_score, days_to_event

    Returns
    -------
    dict with full pricing recommendation
    """
    # ── Step 1: ML model predicts the APIQ-baseline "fair price" ─────────────
    row = apiq_snapshot.copy()
    row["price_vs_competitor"]  = row["apiq_current_price"] - row["competitor_price"]
    row["competitor_ratio"]     = row["apiq_current_price"] / max(row["competitor_price"], 1)
    row["urgency_score"]        = row["demand_trend"] / max(row["days_to_departure"], 1)
    row["log_base_route_price"] = math.log1p(row["base_route_price"])

    dtd = row["days_to_departure"]
    if   dtd <=  7: row["dtd_bucket"] = "0-7"
    elif dtd <= 14: row["dtd_bucket"] = "8-14"
    elif dtd <= 30: row["dtd_bucket"] = "15-30"
    elif dtd <= 60: row["dtd_bucket"] = "31-60"
    elif dtd <= 90: row["dtd_bucket"] = "61-90"
    elif dtd <=180: row["dtd_bucket"] = "91-180"
    else:           row["dtd_bucket"] = "181+"

    df_row     = pd.DataFrame([row])
    base_price = float(pipeline.predict(df_row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0])

    # ── Step 2: Scout multiplier applied on top ───────────────────────────────
    multiplier   = compute_event_multiplier(scout_vector, row["load_factor"])
    final_price  = round(base_price * multiplier, 2)
    current      = row["apiq_current_price"]
    delta        = final_price - current
    delta_pct    = (delta / current) * 100

    return {
        # Prices
        "apiq_current_price":  round(current,    2),
        "ml_base_price":       round(base_price, 2),
        "event_multiplier":    multiplier,
        "final_optimal_price": final_price,
        "price_delta":         round(delta,      2),
        "price_change_pct":    round(delta_pct,  2),
        # Event context
        "event_name":          scout_vector.get("event_name",  "N/A"),
        "event_score":         scout_vector.get("event_score", 0),
        # Action
        "action":              _action_label(delta_pct, row["load_factor"],
                                             scout_vector.get("event_score", 0)),
    }


def _action_label(pct: float, load_factor: float, event_score: float) -> str:
    if pct >= 40:
        return "🚀 AGGRESSIVE SPIKE — Close low-fare classes (N/Q/V). Open Event Fare."
    if pct >= 20:
        return "📈 STRONG INCREASE — Throttle Economy discounts. Promote Business."
    if pct >= 8:
        return "⬆️  MODERATE UPLIFT — Minor price bump. Monitor demand velocity."
    if pct <= -5:
        return "⬇️  SLIGHT DECREASE — Stimulate demand. Open discount classes."
    if load_factor > 0.85 and event_score >= 7:
        return "✅ HOLD — High load + big event. Last seats at premium."
    return "✅ HOLD — Stable pricing. No action required."


# ═════════════════════════════════════════════════════════════════════════════
# 6. HOW TO CALL AT RUNTIME
#    predict_with_scout() is your integration point.
#    The scout_vector comes LIVE from your LLM Scout — nothing is hardcoded.
#
#    pipeline = joblib.load("pricing_model.pkl")
#
#    result = predict_with_scout(
#        pipeline,
#        apiq_snapshot = < live dict from APIQ engine >,
#        scout_vector  = < live Impact Vector from your LLM Scout >
#    )
# ═════════════════════════════════════════════════════════════════════════════



# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  SOFT SIGNAL AGENT — XGBoost Pricing Model  |  v3.0")
    print("  Training on APIQ-only data; Scout signals applied at runtime")
    print("=" * 70)

    # ── Step 1: Generate data if needed ──────────────────────────────────────
    if not os.path.exists(DATA_PATH):
        print(f"\n⚠️  '{DATA_PATH}' not found — running data generator …")
        import generate_mock_data  # noqa: F401

    # ── Step 2: Load & engineer ───────────────────────────────────────────────
    X, y, df_full = load_and_engineer(DATA_PATH)

    # ── Step 3: Train XGBoost ─────────────────────────────────────────────────
    pipeline, preds, X_test, y_test = train_model(X, y)

    # ── Step 4: Cross-validate ────────────────────────────────────────────────
    cross_validate_xgboost(X, y)

    # ── Step 5: Retrain on full data, save ────────────────────────────────────
    print(f"\n🔄  Retraining XGBoost on full dataset …")
    pipeline.fit(X, y)
    save_model(pipeline)

    # ── Step 6: Accuracy summary ──────────────────────────────────────────────
    print("=" * 70)
    print("  BASELINE ACCURACY  (test set — APIQ-only model)")
    print("=" * 70)
    test_idx = X_test.index
    test_df  = df_full.loc[test_idx].copy()
    test_df["predicted_base"] = preds
    test_df["base_delta"]     = test_df["predicted_base"] - test_df["apiq_current_price"]

    mae  = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    print(f"\n  MAE  : ${mae:.2f}   RMSE : ${rmse:.2f}")
    print(f"  Avg APIQ price        : ${test_df['apiq_current_price'].mean():,.2f}")
    print(f"  Avg Predicted base    : ${test_df['predicted_base'].mean():,.2f}")
    print(f"  Avg baseline delta    : ${test_df['base_delta'].mean():,.2f}  per seat")

    # ── Step 7: Live demo recommendations ────────────────────────────────────
    print("\n" + "=" * 70)
    print("  LIVE DEMO — Soft Signal Agent Recommendations")
    print("  (Scout Impact Vectors injected from LLM Scout output)")
    print("=" * 70)

    demo_cases = [
        {
            "label": "🎸  Taylor Swift Eras Tour — London (Low Load, Early Window)",
            "apiq_snapshot": {
                "apiq_current_price":  320.00,
                "load_factor":         0.18,
                "seats_remaining_pct": 0.82,
                "days_to_departure":   72,
                "base_route_price":    590.00,
                "competitor_price":    310.00,
                "demand_trend":        1.2,
                "total_seats":         180,
                "seats_sold":          32,
                "is_weekend_flight":   1,
                "is_holiday_adjacent": 0,
                "seat_class":          "E",
            },
            "scout_vector": {
                "event_name":      "Taylor Swift Eras Tour – London",
                "event_type":      "Concert",
                "event_score":     10.0,
                "venue_capacity":  90000,
                "sentiment_score": 0.97,
                "days_to_event":   70,
            },
        },
        {
            "label": "🏎️  F1 Las Vegas Grand Prix (Near-Full Flight, 6 Days Out)",
            "apiq_snapshot": {
                "apiq_current_price":  950.00,
                "load_factor":         0.88,
                "seats_remaining_pct": 0.12,
                "days_to_departure":   6,
                "base_route_price":    780.00,
                "competitor_price":    920.00,
                "demand_trend":        9.5,
                "total_seats":         160,
                "seats_sold":          141,
                "is_weekend_flight":   1,
                "is_holiday_adjacent": 0,
                "seat_class":          "E",
            },
            "scout_vector": {
                "event_name":      "F1 Las Vegas Grand Prix",
                "event_type":      "Sports",
                "event_score":     10.0,
                "venue_capacity":  170000,
                "sentiment_score": 0.95,
                "days_to_event":   6,
            },
        },
        {
            "label": "🎵  Tomorrowland Festival — Brussels (Business Class, 45 Days)",
            "apiq_snapshot": {
                "apiq_current_price":  1800.00,
                "load_factor":         0.45,
                "seats_remaining_pct": 0.55,
                "days_to_departure":   45,
                "base_route_price":    1800.00,
                "competitor_price":    1750.00,
                "demand_trend":        3.1,
                "total_seats":         30,
                "seats_sold":          14,
                "is_weekend_flight":   1,
                "is_holiday_adjacent": 0,
                "seat_class":          "B",
            },
            "scout_vector": {
                "event_name":      "Tomorrowland Festival 2026",
                "event_type":      "Festival",
                "event_score":     9.0,
                "venue_capacity":  200000,
                "sentiment_score": 0.88,
                "days_to_event":   43,
            },
        },
        {
            "label": "🏆  ICC Cricket World Cup Final — Kolkata (Low Hype, Weekend)",
            "apiq_snapshot": {
                "apiq_current_price":  410.00,
                "load_factor":         0.62,
                "seats_remaining_pct": 0.38,
                "days_to_departure":   20,
                "base_route_price":    550.00,
                "competitor_price":    395.00,
                "demand_trend":        4.8,
                "total_seats":         190,
                "seats_sold":          118,
                "is_weekend_flight":   1,
                "is_holiday_adjacent": 1,
                "seat_class":          "E",
            },
            "scout_vector": {
                "event_name":      "ICC Cricket World Cup Final",
                "event_type":      "Sports",
                "event_score":     8.5,
                "venue_capacity":  66000,
                "sentiment_score": 0.80,
                "days_to_event":   19,
            },
        },
        {
            "label": "💼  Tech Conference — Singapore (Niche Event, Business Class)",
            "apiq_snapshot": {
                "apiq_current_price":  700.00,
                "load_factor":         0.35,
                "seats_remaining_pct": 0.65,
                "days_to_departure":   30,
                "base_route_price":    700.00,
                "competitor_price":    680.00,
                "demand_trend":        1.5,
                "total_seats":         35,
                "seats_sold":          12,
                "is_weekend_flight":   0,
                "is_holiday_adjacent": 0,
                "seat_class":          "B",
            },
            "scout_vector": {
                "event_name":      "Supercomputing Asia 2026",
                "event_type":      "Conference",
                "event_score":     4.0,
                "venue_capacity":  8000,
                "sentiment_score": 0.30,
                "days_to_event":   29,
            },
        },
    ]

    for case in demo_cases:
        result = predict_with_scout(pipeline, case["apiq_snapshot"], case["scout_vector"])
        sign   = "+" if result["price_delta"] >= 0 else ""
        print(f"\n  {case['label']}")
        print(f"    APIQ Current Price   : $ {result['apiq_current_price']:>9.2f}")
        print(f"    ML Base Price        : $ {result['ml_base_price']:>9.2f}  (internal optimum)")
        print(f"    Scout Multiplier     :  ×{result['event_multiplier']:.4f}"
              f"  ← from {result['event_name']} (score {result['event_score']})")
        print(f"    ── Final Optimal     : $ {result['final_optimal_price']:>9.2f}"
              f"  ({sign}{result['price_change_pct']:.1f}% vs APIQ)")
        print(f"    Revenue Captured     : {sign}$ {result['price_delta']:>8.2f} per seat")
        print(f"    Recommendation       : {result['action']}")

    print("\n" + "=" * 70)
    print("  ✅  XGBoost training & live recommendations complete.")
    print("  ℹ️   At runtime, pass your Scout's Impact Vector to")
    print("       predict_with_scout(pipeline, apiq_snapshot, scout_vector)")
    print("=" * 70 + "\n")

