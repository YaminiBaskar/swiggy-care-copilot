"""Part F: the Swiggy Care Copilot API (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
UI:     http://127.0.0.1:8000/       (chat with the agent, see its steps, route a ticket)
Docs:   http://127.0.0.1:8000/docs
"""
from datetime import date
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.data import CLEAN_ORDERS, iqr_fences
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0")
SESSIONS: dict[str, Memory] = {}   # one Memory per session_id
_fences = {}


def high_value_fences():
    """IQR fences of order_value_inr on the cleaned orders (same rule as Part A)."""
    if "f" not in _fences:
        _fences["f"] = iqr_fences(pd.read_csv(CLEAN_ORDERS)["order_value_inr"])
    return _fences["f"]


class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (everything except refund_requested)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0, lt=15)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=18, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: Optional[bool] = None   # computed with the Part A IQR rule if not given


class TicketIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class AskIn(BaseModel):
    message: str
    session_id: str = Field(min_length=1, max_length=64)


@app.get("/", include_in_schema=False)
def ui():
    """Browser UI for the copilot (ui/index.html): chat, agent trace and ticket routing."""
    return FileResponse("ui/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": DEFAULT_VERSION, "model": load_model(DEFAULT_VERSION)["name"],
            "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    d = order.model_dump()
    d["order_date"] = d["order_date"].isoformat()
    if d["is_high_value_order"] is None:
        lo, hi = high_value_fences()
        d["is_high_value_order"] = not (lo <= d["order_value_inr"] <= hi)
    try:
        p = predict_one(d)
    except Exception as e:  # never crash the server
        raise HTTPException(status_code=500, detail=f"prediction failed: {e}")
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "high_risk": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    mem = SESSIONS.setdefault(req.session_id, Memory())
    try:
        r = run_agent(req.message, mem)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"agent failed: {e}")
    return jsonable_encoder({"session_id": req.session_id, "turn": r["turn"], "answer": r["answer"],
                             "tools_called": r["tools_called"], "trace": r["trace"]},
                            custom_encoder={float: lambda x: round(x, 4)})
