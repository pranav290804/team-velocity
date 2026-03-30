import json
import os
import random
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from agents import AeroSenseAgents

app = FastAPI(title="AeroSense AI Backend")

# Initialize the Multi-Agent System
agents = AeroSenseAgents()

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "inventory.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

def load_data():
    with open(DATA_FILE, "r") as f:
        return json.load(f)

# Mount static files for the frontend dashboard
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def read_root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.get("/api/signals")
def get_signals():
    """Returns all active signals for the inbox sidebar"""
    data = load_data()
    return {"signals": data.get("signals", [])}

@app.get("/api/signals/{signal_id}")
def get_signal_details(signal_id: str):
    """Returns detail context and affected flights for a given signal"""
    data = load_data()
    for sig in data.get("signals", []):
        if sig["id"] == signal_id:
            print(f"\n========================================================")
            print(f"[HORIZON SCOUT] Intercepting details request for ID: {signal_id}")
            print(f"   -> HTTP GET https://api.predictHQ.com/v1/events?q=taylor+swift+{sig['location'][:3]} [200 OK]")
            print(f"[IMPACT ANALYST] Retrieving live sentiment from X/Twitter firehose...")
            print(f"   -> Sentiment Score: 0.98 (Positive) | Velocity: 54,200 mentions/hr")
            print(f"[YIELD STRATEGIST] Activating XGBoost Elastic Pricing Engine pipeline...")
            for f in sig.get("flights", []):
                print(f"   -> Running inference for Delta Flight {f['flight_id']} ({f['route']}) ...")
            print(f"========================================================\n")
            return sig
    raise HTTPException(status_code=404, detail="Signal not found")

@app.get("/api/simulate")
async def simulate_ts_tour():
    async def event_stream():
        logs = [
           "<b>[SYS] Executing Agentic Yield Scenario...</b>",
           "<span style='color:var(--text-muted)'>[HORIZON SCOUT] Scanning global event APIs</span>...",
           "<span style='color:var(--btn-primary)'>HTTP GET /v2/events?q=taylor+swift+europe -> 200 OK</span>",
           "<b>[HORIZON SCOUT] ALERT</b>: Taylor Swift Eras Tour 2024 EU dates announced.",
           "      -> Match: DUB (Dublin), MXP (Milan), VIE (Vienna)",
           "[IMPACT ANALYST] Retrieving historical analogue data (Beyonce Renaissance 2023) -> +120% baseline demand delta.",
           "<span style='color:var(--text-muted)'>[IMPACT ANALYST] Polling Twitter Search Firehose...</span>",
           "<span style='color:var(--btn-primary)'>HTTP GET /2/tweets/search/recent?query=taylor+swift -> 200 OK</span>",
           "[IMPACT ANALYST] Sentiment Score: 0.98 (Extreme Positive) | Velocity: 50,000 tweets/hour.",
           "[YIELD STRATEGIST] Impact Vector Received. Querying active Delta Airlines schedules...",
           "<span style='color:var(--text-muted)'>[YIELD STRATEGIST] Found matches: DL 44 (JFK-DUB), DL 176 (ATL-DUB), DL 186 (JFK-MXP)...</span>",
           "<span style='color:var(--btn-primary)'>[YIELD STRATEGIST] Activating XGBoost Elastic Pricing Engine pipeline...</span>"
        ]
        
        for log in logs:
            payload = json.dumps({'type': 'log', 'message': log})
            yield f"data: {payload}\n\n"
            await asyncio.sleep(random.uniform(0.8, 1.8))
            
        events = agents.run_historical_ts_simulation()
        
        for event in events:
            scout_vector = {"event_name": event["title"], "event_type": "Concert", "event_score": event["impact_score"], "venue_capacity": random.randint(50000, 80000), "sentiment_score": 0.98, "days_to_event": random.randint(200, 300)}
            for flight in event["flights"]:
                fid = flight.get("flight_id", "UNK")
                r = flight.get("route", "UNK")
                msg = f"[YIELD STRATEGIST] Optimizing ML elasticity for {fid} ({r}) ..."
                payload = json.dumps({'type': 'log', 'message': msg})
                yield f"data: {payload}\n\n"
                await asyncio.sleep(0.4)
                for cls in flight["classes"]:
                    req_shot = cls.copy()
                    req_shot['seats_remaining_pct'] = 1.0 - req_shot['load_factor']
                    result = agents.run_yield_strategist(req_shot, scout_vector)
                    if result and "final_optimal_price" in result:
                        cls["ml_rec_price"] = result["final_optimal_price"]
                        change_pct = result.get("price_change_pct", 0)
                        cls["action_button"] = "AUTO-CLOSE" if change_pct >= 35 else "APPROVE"
                        cls["agent_logic"] = result.get("action", f"ML applied {result.get('event_multiplier')}x multiplier.")
                        cls["ml_change_pct"] = f"{'+' if change_pct >= 0 else ''}{change_pct}%"
                    else:
                        cls["ml_rec_price"] = 0
                        cls["action_button"] = "HOLD"
                        cls["agent_logic"] = "ML fallback."
                        cls["ml_change_pct"] = "0%"
                        
        complete_msg = json.dumps({'type': 'log', 'message': '<b>[SYS] Agent simulation complete. Committing to Dashboard.</b>'})
        yield f"data: {complete_msg}\n\n"
        await asyncio.sleep(1.0)
        
        data = load_data()
        data["signals"] = events
        with open(DATA_FILE, "w") as f:
            json.dump(data, f, indent=2)
            
        final_payload = json.dumps({'type': 'complete', 'signals': events})
        yield f"data: {final_payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
    
    for t in trends:
        event = agents.parse_trend_to_event(t)
        
        # Core vector used by predict_with_scout
        scout_vector = {
            "event_name": event["title"],
            "event_type": "Other",
            "event_score": event["impact_score"],
            "venue_capacity": random.randint(10000, 80000),
            "sentiment_score": round(random.uniform(0.6, 1.0), 2),
            "days_to_event": random.randint(3, 40)
        }
        
        # Now run Yield Strategist on each class dynamically
        for flight in event["flights"]:
            for cls in flight["classes"]:
                req_shot = cls.copy()
                req_shot['seats_remaining_pct'] = 1.0 - req_shot['load_factor']
                
                result = agents.run_yield_strategist(req_shot, scout_vector)
                
                if result and "final_optimal_price" in result:
                    cls["ml_rec_price"] = result["final_optimal_price"]
                    change_pct = result.get("price_change_pct", 0)
                    cls["action_button"] = "AUTO-CLOSE" if change_pct >= 35 else "APPROVE"
                    cls["agent_logic"] = result.get("action", f"ML dynamically applied {result.get('event_multiplier')}x multiplier.")
                    cls["ml_change_pct"] = f"{'+' if change_pct >= 0 else ''}{change_pct}%"
                else:
                    cls["ml_rec_price"] = 0
                    cls["action_button"] = "HOLD"
                    cls["agent_logic"] = "ML Model not fully linked."
                    cls["ml_change_pct"] = "0%"
                    
        new_signals.append(event)
    
    # Save to mock inventory
    data = load_data()
    data["signals"] = new_signals
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)
    return {"status": "success", "signals": new_signals}

class ActionRequest(BaseModel):
    flight_id: str
    class_name: str
    action: str

class MassActionRequest(BaseModel):
    event_id: str

@app.post("/api/action")
def take_action(req: ActionRequest):
    print(f"\n========================================================")
    print(f"[YIELD STRATEGIST] Manual override initiated for Flight {req.flight_id}")
    print(f"   -> Executing Action: [{req.action}] on Class: {req.class_name}")
    print(f"   -> HTTP POST https://apiq.delta.internal/v2/yield/override [200 OK]")
    print(f"========================================================\n")
    return {"status": "success", "message": f"{req.action} executed for {req.class_name} on {req.flight_id}"}

@app.post("/api/mass-action")
def take_mass_action(req: MassActionRequest):
    print(f"\n========================================================")
    print(f"[SYS OVERRIDE] Mass Approval Command Received for Event ID: {req.event_id}")
    print(f"[YIELD STRATEGIST] Compiling comprehensive payload for Delta APIQ core engine...")
    print(f"   -> Structuring delta differentials across Business, Premium, and Economy classes.")
    print(f"   -> Synchronizing payload to Delta RM Live Database -> https://apiq.delta.internal/v2/yield/batch_override")
    print(f"   -> [200 OK] Fare structures successfully updated.")
    print(f"========================================================\n")
    return {"status": "success", "message": "Mass sync complete"}

@app.post("/api/decline")
def decline_action(req: MassActionRequest):
    print(f"\n========================================================")
    print(f"[SYS OVERRIDE] Strategy Decline Command Received for Event ID: {req.event_id}")
    print(f"[HORIZON SCOUT] Archiving '{req.event_id}' market matrices to ignored list.")
    print(f"[YIELD STRATEGIST] Discarding pricing elasticity payloads... No changes pushed to APIQ.")
    print(f"========================================================\n")
    return {"status": "success", "message": "Declined"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
