"""Inspection clock for one restaurant, as of the last date in the data.

Usage: python3 src/predict.py <CAMIS>

Prints days since the cycle's final inspection, the posted window, the empirical chance of an
initial inspection in the next 30 and 90 days, and a 5-item prep checklist.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clock  # noqa: E402
import repeat  # noqa: E402


def explain(camis: str, as_of=clock.DATA_END):
    c = clock.load_cycles()
    d = clock.durations_as_of(c, as_of)
    mine = d[d["camis"] == camis].sort_values("final_date")
    if mine.empty:
        return f"No graded cycle since {clock.START.date()} for CAMIS {camis}."
    last = mine.iloc[-1]
    if last["obs"] == 1:
        return "Latest cycle already has its next initial inspection."
    elapsed = int(last["elapsed"]) if "elapsed" in last else int((as_of - last["final_date"]).days)
    band = last["band"]
    t = d[(d["band"] == band) & (d["boro"] == last["boro"])]
    if len(t) < 200:
        t = d[d["band"] == band]
    lo, hi = clock.POSTED[band]
    lines = [
        f"CAMIS {camis} | {last['cuisine']} | {last['boro']}",
        f"Last cycle score {last['cycle_score']:.0f} (band {band}), final inspection {last['final_date'].date()}, {elapsed} days ago as of {as_of.date()}",
        f"Posted window for the next initial: {lo}-{hi} days after the final inspection ({'past it' if elapsed > hi else 'inside it' if elapsed >= lo else 'not yet'})",
    ]
    for h in (30, 90):
        p = clock.conditional_prob(t["dur"].to_numpy(), t["obs"].to_numpy(), np.array([elapsed]), h)[0]
        lines.append(f"Chance of an initial inspection in the next {h} days: {p:.0%}")
    med = clock.km_quantile(t["dur"].to_numpy(), t["obs"].to_numpy(), 0.5)
    lines.append(f"Typical (median) gap for this band and borough: {med:.0f} days")
    pairs = repeat.load_pairs()
    model = repeat.fit(pairs)
    prev = set(str(last["codes"]).split()) if isinstance(last["codes"], str) else set()
    top = repeat.rank(model, prev, last["cuisine"] if isinstance(last["cuisine"], str) else "Unknown", "blend")
    raw = pd.read_csv(clock.ROOT / "data" / "raw.csv", dtype=str, usecols=["violation_code", "violation_description"]).dropna()
    desc = raw.groupby("violation_code")["violation_description"].first()
    lines.append("Prep checklist (most likely codes next time):")
    for k in top:
        tag = " [cited last time]" if k in prev else ""
        lines.append(f"  {k}{tag}: {desc.get(k, '')[:100]}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(explain(sys.argv[1]))
