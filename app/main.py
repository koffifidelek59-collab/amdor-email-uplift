"""Scoring API of the e-mail uplift model.

Run from the project folder:   uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs to try it.
"""
import json
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                      # makes uplift_model importable for joblib
MODEL = joblib.load(ROOT / "models" / "uplift_two_model.joblib")
META = json.loads((ROOT / "models" / "model_metadata.json").read_text())

app = FastAPI(title="AMDOR e-mail uplift scoring", version="1.0",
              description="Predicted change of the visit probability if the customer is e-mailed, "
                          "and the send / do not send decision for a 30 % budget.")


class Customer(BaseModel):
    recency: int = Field(..., ge=1, le=12, description="months since last purchase")
    history: float = Field(..., ge=0, description="amount spent in the past year, USD")
    mens: Literal[0, 1] = Field(..., description="bought men's merchandise in the past year")
    womens: Literal[0, 1] = Field(..., description="bought women's merchandise in the past year")
    newbie: Literal[0, 1] = Field(..., description="new customer in the past twelve months")
    zip_code: Literal["Urban", "Suburban", "Rural"]
    channel: Literal["Phone", "Web", "Multichannel"]


class Score(BaseModel):
    p_visit_if_emailed: float
    p_visit_if_not_emailed: float
    uplift: float
    decision: Literal["send", "do not send"]
    send_cutoff: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": META["model"], "budget_share": META["budget_share"]}


@app.post("/score", response_model=Score)
def score(c: Customer) -> Score:
    row = pd.DataFrame([c.model_dump()])
    p1, p0 = MODEL.predict_parts(row)
    u = float(p1[0] - p0[0])
    cut = float(META["send_cutoff_uplift"])
    return Score(p_visit_if_emailed=round(float(p1[0]), 4), p_visit_if_not_emailed=round(float(p0[0]), 4),
                 uplift=round(u, 4), decision="send" if u >= cut else "do not send", send_cutoff=round(cut, 4))
