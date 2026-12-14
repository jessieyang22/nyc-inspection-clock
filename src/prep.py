"""Collapse NYC DOHMH violation rows into one row per inspection and link inspection cycles.

Input: data/raw.csv (NYC Open Data dataset 43nn-pn8j, one row per violation).
Output: data/inspections.parquet-like CSV and data/cycles.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INITIAL_TYPES = {
    "Cycle Inspection / Initial Inspection",
    "Pre-permit (Operational) / Initial Inspection",
}
REINSPECT_TYPES = {
    "Cycle Inspection / Re-inspection",
    "Pre-permit (Operational) / Re-inspection",
}


def band(score: float) -> str:
    """Posted DOHMH band for the cycle score (0-13 A, 14-27 B, 28+ C)."""
    if score <= 13:
        return "0-13"
    if score <= 27:
        return "14-27"
    return "28+"


# Posted next-cycle windows in months (DOHMH "Inspection Cycle and Letter Grading" sheet).
POSTED_WINDOW_MONTHS = {"0-13": (11, 13), "14-27": (5, 7), "28+": (3, 5)}
DAYS_PER_MONTH = 30.4375


def load_inspections(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["inspection_date"]).dt.normalize()
    raw = raw[raw["date"].dt.year > 1900]
    raw["score"] = pd.to_numeric(raw["score"], errors="coerce")
    g = raw.groupby(["camis", "date", "inspection_type"], as_index=False)
    insp = g.agg(
        score=("score", "max"),
        codes=("violation_code", lambda s: " ".join(sorted(set(s.dropna())))),
        cuisine=("cuisine_description", "first"),
        boro=("boro", "first"),
        closed=("action", lambda s: s.fillna("").str.contains("Closed by DOHMH").any()),
    )
    return insp.sort_values(["camis", "date"]).reset_index(drop=True)


def build_cycles(insp: pd.DataFrame) -> pd.DataFrame:
    """One row per initial inspection, with its re-inspection (if any) and the next initial."""
    rows = []
    for camis, grp in insp.groupby("camis", sort=False):
        grp = grp.sort_values("date")
        inits = grp[grp["inspection_type"].isin(INITIAL_TYPES) & grp["score"].notna()]
        reins = grp[grp["inspection_type"].isin(REINSPECT_TYPES) & grp["score"].notna()]
        init_dates = list(inits["date"])
        for i, (_, r) in enumerate(inits.iterrows()):
            nxt = init_dates[i + 1] if i + 1 < len(init_dates) else pd.NaT
            cyc_window = grp[(grp["date"] >= r["date"]) & ((grp["date"] < nxt) if pd.notna(nxt) else True)]
            cyc_window = cyc_window[cyc_window["inspection_type"].str.startswith(("Cycle Inspection", "Pre-permit (Operational)"))]
            last_date = cyc_window["date"].max()
            win = reins[(reins["date"] > r["date"]) & ((reins["date"] < nxt) if pd.notna(nxt) else True)]
            re_date = win["date"].iloc[0] if len(win) else pd.NaT
            re_score = win["score"].iloc[0] if len(win) else float("nan")
            cyc_score = r["score"] if r["score"] <= 13 or pd.isna(re_score) else max(r["score"], re_score)
            rows.append(
                dict(
                    camis=camis,
                    init_type=r["inspection_type"],
                    init_date=r["date"],
                    init_score=r["score"],
                    codes=r["codes"],
                    cuisine=r["cuisine"],
                    boro=r["boro"],
                    re_date=re_date,
                    re_score=re_score,
                    last_date=last_date,
                    cycle_score=cyc_score,
                    band=band(cyc_score),
                    init_band=band(r["score"]),
                    next_init_date=nxt,
                    next_codes=inits["codes"].iloc[i + 1] if i + 1 < len(init_dates) else None,
                )
            )
    cyc = pd.DataFrame(rows)
    cyc["gap_days"] = (cyc["next_init_date"] - cyc["init_date"]).dt.days
    return cyc


def main(raw_path: str = str(ROOT / "data" / "raw.csv")) -> None:
    raw = pd.read_csv(raw_path, dtype=str)
    insp = load_inspections(raw)
    insp.to_csv(ROOT / "data" / "inspections.csv", index=False)
    cyc = build_cycles(insp)
    cyc.to_csv(ROOT / "data" / "cycles.csv", index=False)
    print(f"violation rows {len(raw):,}  inspections {len(insp):,}  cycles {len(cyc):,}  restaurants {cyc.camis.nunique():,}")


if __name__ == "__main__":
    main(*sys.argv[1:])
