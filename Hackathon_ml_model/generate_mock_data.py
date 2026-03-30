"""
=============================================================================
MOCK APIQ DATA GENERATOR
=============================================================================
Simulates the internal airline pricing engine (APIQ) output.
Each row represents ONE flight-seat-class snapshot at a point in time.

NOTE: No event / soft-signal data is generated here.
      That data comes live from the LLM Scout agent at prediction time.

Columns generated:
  INTERNAL (APIQ / Inventory):
    - flight_number        : Airline code + flight number  (e.g., AI-204)
    - airline              : Carrier name
    - source_iata          : Origin airport code
    - destination_iata     : Destination airport code
    - departure_date       : Scheduled departure date
    - days_to_departure    : Days from today (March 29, 2026) to departure
    - seat_class           : F / B / E  (First / Business / Economy)
    - seat_class_label     : Human-readable label
    - total_seats          : Total seats in that class on the flight
    - seats_sold           : Seats already booked
    - load_factor          : seats_sold / total_seats  (0.0 – 1.0)
    - seats_remaining_pct  : 1 - load_factor
    - base_route_price     : Historical average fare for this route + class
    - competitor_price     : Lowest rival fare scraped by APIQ
    - apiq_current_price   : APIQ-engine generated current selling price
    - demand_trend         : 7-day rolling booking velocity (bookings / day)
    - is_weekend_flight    : 1 if departure is Fri / Sat / Sun else 0
    - is_holiday_adjacent  : 1 if ±2 days around a public holiday else 0

  TARGET:
    - optimal_base_price   : "Correct" APIQ-only price a revenue manager
                             would set  (no event context).
                             The ML model learns this baseline; the Scout's
                             live event signal then applies an on-top
                             multiplier at inference time.
=============================================================================
"""

import random
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ── reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── constants ─────────────────────────────────────────────────────────────────
TODAY    = date(2026, 3, 29)
NUM_ROWS = 2000

# Route catalogue  (source, destination, economy_base, business_base, first_base)
ROUTES = [
    ("DEL", "LHR", 550,  1800, 4500),
    ("BOM", "JFK", 700,  2200, 5500),
    ("BLR", "SIN", 200,   700, 2000),
    ("DEL", "DXB", 180,   600, 1800),
    ("HYD", "BKK", 250,   800, 2200),
    ("MAA", "CDG", 620,  1900, 4800),
    ("CCU", "LHR", 580,  1750, 4400),
    ("DEL", "ORD", 750,  2300, 5800),
    ("BOM", "FRA", 640,  1950, 4900),
    ("BLR", "AMS", 610,  1850, 4700),
    ("DEL", "NRT", 420,  1400, 3500),
    ("BOM", "SYD", 800,  2500, 6200),
    ("BLR", "LAS", 780,  2400, 6000),
    ("DEL", "BRU", 590,  1800, 4600),
    ("HYD", "MAN", 560,  1700, 4300),
]

AIRLINES = ["Air India", "IndiGo", "Vistara", "SpiceJet", "GoFirst"]

SEAT_CLASSES = {
    "E": {"label": "Economy",  "seats": (150, 200)},
    "B": {"label": "Business", "seats": (20,  40)},
    "F": {"label": "First",    "seats": (8,   16)},
}

# Indian public holidays 2026 (approximate)
HOLIDAYS_2026 = [
    date(2026, 1, 26), date(2026, 3, 25), date(2026, 4, 2),
    date(2026, 4, 14), date(2026, 5, 1),  date(2026, 8, 15),
    date(2026, 10, 2), date(2026, 10, 20), date(2026, 11, 4),
    date(2026, 12, 25),
]


# ── helpers ───────────────────────────────────────────────────────────────────

def is_holiday_adjacent(d: date) -> int:
    return int(any(abs((d - h).days) <= 2 for h in HOLIDAYS_2026))


def generate_flight_number(airline: str) -> str:
    codes = {"Air India": "AI", "IndiGo": "6E", "Vistara": "UK",
             "SpiceJet": "SG", "GoFirst": "G8"}
    return f"{codes[airline]}-{random.randint(100, 999)}"


def apiq_price(base: float, load_factor: float, dtd: int,
               competitor: float, is_weekend: int, is_holiday: int) -> float:
    """
    Simulate APIQ engine pricing logic:
      - Base fare × load-factor uplift  (S-curve)
      - Days-to-departure curve
      - Competitor anchor pull  (15 %)
      - Weekend / holiday bump
    """
    # S-curve load-factor uplift
    lf_multiplier = 1.0 + 0.8 * (1 / (1 + math.exp(-10 * (load_factor - 0.7))))

    # DTD curve
    if   dtd > 90: dtd_factor = 0.85
    elif dtd > 60: dtd_factor = 0.95
    elif dtd > 30: dtd_factor = 1.00
    elif dtd > 14: dtd_factor = 1.10
    elif dtd >  7: dtd_factor = 1.25
    else:          dtd_factor = 1.45

    price = base * lf_multiplier * dtd_factor
    price = price * 0.85 + competitor * 0.15          # competitor anchor
    price *= (1 + 0.05 * is_weekend + 0.04 * is_holiday)
    return round(price * random.uniform(0.97, 1.03), 2)  # ±3 % noise


def optimal_base_price(apiq: float, load_factor: float,
                       dtd: int, competitor: float) -> float:
    """
    Ground-truth 'correct' APIQ-only price.
    This is what a senior revenue manager would set given ONLY internal data
    (no event context). The ML model learns this baseline.
    """
    # Scarcity premium
    if   load_factor > 0.90: scarcity = 0.12
    elif load_factor > 0.75: scarcity = 0.07
    elif load_factor > 0.50: scarcity = 0.02
    else:                    scarcity = -0.03   # stimulate with slight discount

    # Time-pressure premium
    if   dtd <= 7:  time_adj = 0.10
    elif dtd <= 14: time_adj = 0.05
    elif dtd <= 30: time_adj = 0.00
    else:           time_adj = -0.03

    # Competitor positioning: if our price > competitor, pull back slightly
    comp_adj = -0.02 if apiq > competitor * 1.10 else 0.01

    multiplier = 1.0 + scarcity + time_adj + comp_adj
    multiplier = max(0.90, min(multiplier, 1.30))   # cap ±30 %
    return round(apiq * multiplier * random.uniform(0.98, 1.02), 2)


# ── main generator ────────────────────────────────────────────────────────────

def generate_dataset(n: int = NUM_ROWS) -> pd.DataFrame:
    records = []

    for _ in range(n):
        # Route
        route = random.choice(ROUTES)
        src, dst, eco_base, bus_base, first_base = route

        # Seat class
        cls_code = random.choices(["E", "B", "F"], weights=[75, 20, 5])[0]
        cls_info = SEAT_CLASSES[cls_code]
        base = {"E": eco_base, "B": bus_base, "F": first_base}[cls_code]

        # Inventory
        total_seats = random.randint(*cls_info["seats"])
        seats_sold  = random.randint(0, total_seats)
        load_factor = round(seats_sold / total_seats, 4)

        # Temporal
        dtd      = random.randint(1, 180)
        dep_date = TODAY + timedelta(days=dtd)
        is_wknd  = int(dep_date.weekday() >= 4)
        is_hol   = is_holiday_adjacent(dep_date)

        # Carrier
        airline   = random.choice(AIRLINES)
        flight_no = generate_flight_number(airline)

        # Market prices
        competitor_price = round(base * random.uniform(0.80, 1.20), 2)
        demand_trend     = round(random.uniform(0.5, total_seats * 0.05), 2)
        curr_price       = apiq_price(base, load_factor, dtd,
                                      competitor_price, is_wknd, is_hol)

        # Target: pure APIQ-baseline optimal price
        opt_price = optimal_base_price(curr_price, load_factor, dtd, competitor_price)

        records.append({
            "flight_number":       flight_no,
            "airline":             airline,
            "source_iata":         src,
            "destination_iata":    dst,
            "departure_date":      dep_date.strftime("%Y-%m-%d"),
            "days_to_departure":   dtd,
            "seat_class":          cls_code,
            "seat_class_label":    cls_info["label"],
            "total_seats":         total_seats,
            "seats_sold":          seats_sold,
            "load_factor":         load_factor,
            "seats_remaining_pct": round(1.0 - load_factor, 4),
            "base_route_price":    base,
            "competitor_price":    competitor_price,
            "apiq_current_price":  curr_price,
            "demand_trend":        demand_trend,
            "is_weekend_flight":   is_wknd,
            "is_holiday_adjacent": is_hol,
            # Target
            "optimal_base_price":  opt_price,
        })

    return pd.DataFrame(records)


# ── run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  SOFT SIGNAL AGENT — Mock APIQ Data Generator")
    print("  (Pure internal / inventory data — no event signals)")
    print("=" * 65)

    df = generate_dataset(NUM_ROWS)

    out_path = "apiq_mock_data.csv"
    df.to_csv(out_path, index=False)

    print(f"\n✅  Generated {len(df):,} rows  →  saved to '{out_path}'")
    print(f"\n📊  Columns  ({len(df.columns)} total):")
    print("    " + ", ".join(df.columns.tolist()))
    print(f"\n📈  Sample rows:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(df[["flight_number", "source_iata", "destination_iata",
              "seat_class", "load_factor", "days_to_departure",
              "apiq_current_price", "competitor_price",
              "optimal_base_price"]].head(8).to_string(index=False))

    print(f"\n📉  Price statistics:")
    print(df[["apiq_current_price", "competitor_price",
              "optimal_base_price"]].describe().round(2).to_string())
    print()

