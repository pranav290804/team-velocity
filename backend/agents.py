import os
import sys
import json
import random
import joblib

try:
    from pytrends.request import TrendReq
except ImportError:
    TrendReq = None


# Dynamically import the user's ML model
ML_MODEL_DIR = r"f:\Team Velocity\Hackathon_ml_model"
sys.path.append(ML_MODEL_DIR)

try:
    from ml_model import predict_with_scout
    HAS_ML_MODEL = True
except ImportError:
    HAS_ML_MODEL = False


class AeroSenseAgents:
    """
    Agentic Brain - Orchestrates three agents:
    1. Horizon Scout
    2. Impact Analyst
    3. Yield Strategist
    """
    def __init__(self):
        self.model_pipeline = None
        self._load_ml_model()

    def _load_ml_model(self):
        model_path = os.path.join(ML_MODEL_DIR, "pricing_model.pkl")
        if HAS_ML_MODEL and os.path.exists(model_path):
            try:
                self.model_pipeline = joblib.load(model_path)
                print(f"✅ Yield Strategist: Connected to ML Action Layer ({model_path})")
            except Exception as e:
                print(f"⚠️ Failed to load ML model: {e}")

    def fetch_live_trends(self):
        """
        Agent 1: Horizon Scout (PyTrends Integration)
        Scans external data (Google Trends) for real-time demand spikes.
        """
        if not TrendReq:
            print("⚠️ PyTrends not installed. Using fallback trends.")
            return ["Taylor Swift Appears", "Olympics Opening", "F1 Final"]
        
        try:
            pytrend = TrendReq(hl='en-US', tz=360)
            df = pytrend.realtime_trending_searches(pn='US')
            trends = df['entityNames'].head(5).tolist()
            # If entityNames contains multiple entities per row, just take the first string or join them
            cleaned_trends = [str(t[0]) if isinstance(t, list) else str(t) for t in trends]
            return cleaned_trends
        except Exception as e:
            print(f"⚠️ PyTrends API limit reached or error: {e}")
            return ["World Cup Qualifier", "Tech Expo 2026", "Global E-Sports Final", "Major Music Festival"]

    def parse_trend_to_event(self, trend_term: str):
        """
        Agent 1 & 2: Horizon Scout + Impact Analyst (Mocked Vertex LLM reasoning)
        Turns a raw search trend into an actionable flight event with multiple classes.
        """
        impacts = [("HIGH", 9.2), ("MED", 7.5), ("LOW", 5.8), ("HIGH", 8.9)]
        locations = ["SINGAPORE", "LONDON", "NEW YORK", "TOKYO", "DUBAI", "PARIS"]
        
        impact_level, score = random.choice(impacts)
        
        event_dict = {
            "id": trend_term.lower().replace(" ", "-").replace("'", "").replace("[", "").replace("]", "").replace(",", ""),
            "title": trend_term.upper()[:25],
            "location": random.choice(locations),
            "date": "LIVE EVENT",
            "impact": impact_level,
            "impact_score": score,
            "estimated_revenue_lift": f"+{random.randint(15, 95)},000",
            "agent_logic": f"Agentic Horizon Scout detected massive search volume for '{trend_term}'. Forecasting spontaneous travel demand to affiliated cities.",
            "recommended_action": f"Apply Dynamic Pricing Model with a base multiplier of 1.{int(score)}x",
            "flights": []
        }
        
        for _ in range(random.randint(2, 4)):
            dtd = random.randint(3, 40)
            base_p = random.randint(300, 700)
            
            flight = {
                "flight_id": f"{random.choice(['SQ','BA','UA','DL'])}-{random.randint(100,999)}",
                "route": f"{random.choice(['JFK','FRA','SFO','LHR'])}-{event_dict['location'][:3].upper()}",
                "date": f"IN {dtd} DAYS",
                "status": "LIVE-TREND",
                "classes": [
                    {
                        "display_class": "Business (J)",
                        "seat_class": "B",
                        "apiq_current_price": base_p * 4.5,
                        "load_factor": random.uniform(0.1, 0.5),
                        "seats_sold": random.randint(5, 15),
                        "total_seats": 30,
                        "days_to_departure": dtd,
                        "base_route_price": base_p * 4.0,
                        "competitor_price": base_p * 4.2,
                        "demand_trend": score / 2.0,
                        "is_weekend_flight": random.choice([0, 1]),
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Premium Eco (W)",
                        "seat_class": "P",
                        "apiq_current_price": base_p * 2,
                        "load_factor": random.uniform(0.3, 0.7),
                        "seats_sold": random.randint(20, 30),
                        "total_seats": 50,
                        "days_to_departure": dtd,
                        "base_route_price": base_p * 1.8,
                        "competitor_price": base_p * 1.9,
                        "demand_trend": score / 1.5,
                        "is_weekend_flight": random.choice([0, 1]),
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Economy (Y)",
                        "seat_class": "E",
                        "apiq_current_price": base_p * 1.2,
                        "load_factor": random.uniform(0.5, 0.95),
                        "seats_sold": random.randint(80, 140),
                        "total_seats": 150,
                        "days_to_departure": dtd,
                        "base_route_price": base_p,
                        "competitor_price": base_p * 0.95,
                        "demand_trend": score,
                        "is_weekend_flight": random.choice([0, 1]),
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Budget (Q)",
                        "seat_class": "E",
                        "apiq_current_price": base_p * 0.8,
                        "load_factor": random.uniform(0.8, 1.0),
                        "seats_sold": random.randint(40, 50),
                        "total_seats": 50,
                        "days_to_departure": dtd,
                        "base_route_price": base_p * 0.8,
                        "competitor_price": base_p * 0.75,
                        "demand_trend": score * 1.2,
                        "is_weekend_flight": random.choice([0, 1]),
                        "is_holiday_adjacent": 0
                    }
                ]
            }
            event_dict["flights"].append(flight)
            
        return event_dict
    
    def run_historical_ts_simulation(self):
        def generate_delta_flight(flt_num, route, dtd, b_price, load_mod=0.0):
            return {
                "flight_id": flt_num,
                "route": route,
                "date": f"IN {dtd} DAYS",
                "status": "TS ERAS",
                "classes": [
                    {
                        "display_class": "Delta One (J)",
                        "seat_class": "B",
                        "apiq_current_price": b_price * 4.5,
                        "load_factor": min(0.99, random.uniform(0.1, 0.4) + load_mod),
                        "seats_sold": random.randint(10, 25),
                        "total_seats": 34,
                        "days_to_departure": dtd,
                        "base_route_price": b_price * 4.0,
                        "competitor_price": b_price * 4.2,
                        "demand_trend": 9.8 / 2.0,
                        "is_weekend_flight": 1,
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Premium Select (W)",
                        "seat_class": "P",
                        "apiq_current_price": b_price * 2,
                        "load_factor": min(0.99, random.uniform(0.2, 0.5) + load_mod),
                        "seats_sold": random.randint(15, 30),
                        "total_seats": 48,
                        "days_to_departure": dtd,
                        "base_route_price": b_price * 1.8,
                        "competitor_price": b_price * 1.9,
                        "demand_trend": 9.8 / 1.5,
                        "is_weekend_flight": 1,
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Main Cabin (Y)",
                        "seat_class": "E",
                        "apiq_current_price": b_price * 1.2,
                        "load_factor": min(0.99, random.uniform(0.4, 0.8) + load_mod),
                        "seats_sold": random.randint(90, 150),
                        "total_seats": 200,
                        "days_to_departure": dtd,
                        "base_route_price": b_price,
                        "competitor_price": b_price * 0.95,
                        "demand_trend": 9.8,
                        "is_weekend_flight": 1,
                        "is_holiday_adjacent": 0
                    },
                    {
                        "display_class": "Basic Economy (E)",
                        "seat_class": "E",
                        "apiq_current_price": b_price * 0.8,
                        "load_factor": min(0.99, random.uniform(0.6, 0.95) + load_mod),
                        "seats_sold": random.randint(20, 30),
                        "total_seats": 30,
                        "days_to_departure": dtd,
                        "base_route_price": b_price * 0.8,
                        "competitor_price": b_price * 0.75,
                        "demand_trend": 9.8 * 1.2,
                        "is_weekend_flight": 1,
                        "is_holiday_adjacent": 0
                    }
                ]
            }

        return [
            {
                "id": "ts-eras-dublin",
                "title": "T. SWIFT ERAS TOUR 2024",
                "location": "DUBLIN (DUB)",
                "date": "JUN 28-30",
                "impact": "HIGH",
                "impact_score": 9.9,
                "estimated_revenue_lift": "+145,000",
                "agent_logic": "Eras Tour EU Dates announced. 60%+ attendees expected to fly. Severe DUB inbound compression.",
                "recommended_action": "Yield Strategist recommends +40-80% Main Cabin hike.",
                "flights": [
                    generate_delta_flight("DL 44", "JFK-DUB", 240, 650, 0.1),
                    generate_delta_flight("DL 176", "ATL-DUB", 240, 700, 0.2),
                    generate_delta_flight("DL 154", "BOS-DUB", 240, 550, 0.15)
                ]
            },
            {
                "id": "ts-eras-milan",
                "title": "T. SWIFT ERAS TOUR 2024",
                "location": "MILAN (MXP)",
                "date": "JUL 13-14",
                "impact": "HIGH",
                "impact_score": 9.8,
                "estimated_revenue_lift": "+122,000",
                "agent_logic": "Massive MXP regional pull. US outbound connecting traffic detected surging 400% on SkyTeam.",
                "recommended_action": "Prioritize Delta One / Premium Select inventory lock.",
                "flights": [
                    generate_delta_flight("DL 186", "JFK-MXP", 255, 750, 0.05),
                    generate_delta_flight("DL 174", "ATL-MXP", 255, 800, 0.1)
                ]
            },
            {
                "id": "ts-eras-vienna",
                "title": "T. SWIFT ERAS TOUR 2024",
                "location": "VIENNA (VIE)",
                "date": "AUG 08-10",
                "impact": "HIGH",
                "impact_score": 9.9,
                "estimated_revenue_lift": "+160,000",
                "agent_logic": "Rare VIE dates causing Central Europe scramble. CDG/AMS connections mapping extreme load vectors.",
                "recommended_action": "Execute Basic Economy (E) auto-close immediately.",
                "flights": [
                    generate_delta_flight("DL 94", "JFK-VIE", 280, 850, 0.3),
                    generate_delta_flight("DL 82", "ATL-CDG", 280, 900, 0.2)
                ]
            }
        ]
    
    def run_horizon_scout(self, signal_text: str):
        return {"event_name": signal_text, "status": "Entities Extracted"}
    
    def run_impact_analyst(self, event_data: dict):
        """
        Agent 2: Impact Analyst (LLM-driven)
        Calculates Demand Score.
        """
        return {"demand_score": 9.2}
    
    def run_yield_strategist(self, flight_snapshot: dict, scout_vector: dict):
        """
        Agent 3: Yield Strategist (Manager)
        Coordinates with ML and updates the dashboard recommendations.
        """
        if self.model_pipeline and flight_snapshot.get('apiq_current_price'):
            try:
                snapshot = flight_snapshot.copy()
                snapshot.setdefault('seats_remaining_pct', 1.0 - flight_snapshot.get('load_factor', 0))
                
                prediction = predict_with_scout(
                    self.model_pipeline,
                    apiq_snapshot=snapshot,
                    scout_vector=scout_vector
                )
                return prediction
            except Exception as e:
                print(f"ML Model Error: {e}")
                
        return {"final_optimal_price": flight_snapshot.get("apiq_current_price", 0) * 1.2}
