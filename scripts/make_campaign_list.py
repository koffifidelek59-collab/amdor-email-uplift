"""Write the campaign list for a given budget.

Example (project folder):
    python scripts/make_campaign_list.py --input data/hillstrom_email_2008.csv --budget 0.30 --output results/campaign_list_30pct.csv
The input needs the seven feature columns of the Hillstrom file; outcome columns, if present, are ignored.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uplift_model import FEATURES, clean  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--input", required=True, help="CSV file of customers")
p.add_argument("--budget", type=float, default=0.30, help="share of customers to e-mail (0 to 1)")
p.add_argument("--output", required=True, help="CSV file to write")
p.add_argument("--cost", type=float, default=0.10, help="cost of one e-mail, USD")
a = p.parse_args()
if not 0 < a.budget <= 1:
    sys.exit("--budget must be between 0 and 1")

model = joblib.load(ROOT / "models" / "uplift_two_model.joblib")
d = clean(pd.read_csv(a.input))
missing = [c for c in FEATURES if c not in d.columns]
if missing:
    sys.exit(f"missing columns: {missing}")
p1, p0 = model.predict_parts(d)
d = d.assign(row_id=range(1, len(d) + 1), p_visit_if_emailed=p1, p_visit_if_not_emailed=p0, uplift=p1 - p0)
n = int(round(a.budget * len(d)))
lst = d.sort_values("uplift", ascending=False, kind="mergesort").head(n)
lst.insert(0, "rank", range(1, n + 1))
cols = ["rank", "row_id"] + FEATURES + ["p_visit_if_emailed", "p_visit_if_not_emailed", "uplift"]
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
lst[cols].round(5).to_csv(a.output, index=False)
print(f"{n:,} of {len(d):,} customers written to {a.output}")
print(f"expected extra visits (sum of predicted uplift): {lst.uplift.sum():,.0f}; cost of the list: ${n * a.cost:,.0f}")
print(f"lowest uplift on the list: {lst.uplift.min():.4f}")
