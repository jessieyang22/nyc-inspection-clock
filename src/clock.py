"""Inspection clock: when does a NYC restaurant's next cycle inspection actually come?

1. Measures actual time from a cycle's final inspection to the next cycle's initial inspection,
   with Kaplan-Meier curves so cycles still waiting at the data cutoff count as censored.
2. Compares that to the posted schedule (24 RCNY §23-03 and §23-04).
3. Backtests a 'will I be inspected in the next 30 / 90 days' forecast as of a fixed date,
   posted rule vs empirical (Kaplan-Meier hazard) model.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_END = pd.Timestamp("2026-12-10")  # last inspection date in the pull
START = pd.Timestamp("2023-01-01")  # dataset keeps ~3 years per restaurant, so earlier history is thin

# Posted windows in days after the cycle's final inspection.
# 14-27 and 28+ from 24 RCNY §23-04(a)(1)-(2). 0-13 has no window in the rule, only "at least annually,
# whenever practicable" (§23-03(a)); the DOHMH inspection-cycle sheet says 11 to 13 months.
POSTED = {"0-13": (335, 396), "14-27": (150, 210), "28+": (90, 150)}


def load_cycles(path=ROOT / "data" / "cycles.csv") -> pd.DataFrame:
    c = pd.read_csv(path, parse_dates=["init_date", "re_date", "last_date", "next_init_date"], dtype={"camis": str})
    # Final inspection of the cycle: the last cycle or pre-permit inspection (initial, re-, compliance,
    # reopening) before the next initial. For 0-13 cycles this is normally the initial itself.
    c["final_date"] = c["last_date"].fillna(c["init_date"])
    return c


def km(durations: np.ndarray, observed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival S(t) evaluated on grid (days)."""
    order = np.argsort(durations)
    d, e = durations[order], observed[order]
    times = np.unique(d[e == 1])
    s, surv_t, surv_v = 1.0, [0.0], [1.0]
    n = len(d)
    idx = 0
    at_risk = n
    for t in times:
        while idx < n and d[idx] < t:
            at_risk -= 1
            idx += 1
        deaths = np.sum((d == t) & (e == 1))
        if at_risk > 0:
            s *= 1 - deaths / at_risk
        surv_t.append(t)
        surv_v.append(s)
    surv_t, surv_v = np.array(surv_t), np.array(surv_v)
    pos = np.searchsorted(surv_t, grid, side="right") - 1
    return surv_v[np.clip(pos, 0, None)]


def km_quantile(durations, observed, q, max_day=1500):
    grid = np.arange(0, max_day)
    s = km(durations, observed, grid)
    hit = np.where(s <= 1 - q)[0]
    return float(grid[hit[0]]) if len(hit) else float("nan")


def durations_as_of(c: pd.DataFrame, as_of: pd.Timestamp):
    """Duration from final inspection to next initial, censored at as_of."""
    c = c[(c["final_date"] >= START) & (c["final_date"] < as_of)].copy()
    seen = c["next_init_date"].notna() & (c["next_init_date"] <= as_of)
    end = c["next_init_date"].where(seen, as_of)
    c["dur"] = (end - c["final_date"]).dt.days.clip(lower=0)
    c["obs"] = seen.astype(int)
    return c


def schedule_table(c: pd.DataFrame) -> pd.DataFrame:
    d = durations_as_of(c, DATA_END)
    rows = []
    for band, (lo, hi) in POSTED.items():
        for cohort in ["2023", "2024", "2025", "all"]:
            s = d[d["band"] == band]
            if cohort != "all":
                s = s[s["final_date"].dt.year == int(cohort)]
            dur, obs = s["dur"].to_numpy(), s["obs"].to_numpy()
            grid = np.array([lo, hi])
            S = km(dur, obs, grid)
            rows.append(
                dict(
                    band=band,
                    cohort=cohort,
                    cycles=len(s),
                    posted_days=f"{lo}-{hi}",
                    km_p25=km_quantile(dur, obs, 0.25),
                    km_median=km_quantile(dur, obs, 0.5),
                    km_p75=km_quantile(dur, obs, 0.75),
                    share_by_window_start=round(1 - S[0], 3),
                    share_by_window_end=round(1 - S[1], 3),
                )
            )
    return pd.DataFrame(rows)


def conditional_prob(dur, obs, elapsed, horizon):
    """P(event in (e, e+h] | no event by e) from KM."""
    grid = np.arange(0, int(max(elapsed.max(), 0) + horizon + 2))
    S = km(dur, obs, grid)
    s_e = S[np.clip(elapsed, 0, len(grid) - 1)]
    s_eh = S[np.clip(elapsed + horizon, 0, len(grid) - 1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(s_e > 0, 1 - s_eh / s_e, 1.0)
    return p


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def backtest(c: pd.DataFrame, as_of=pd.Timestamp("2025-12-01"), horizons=(30, 90)):
    train = durations_as_of(c, as_of)
    # Restaurants waiting at as_of: latest cycle whose final inspection is before as_of and no new initial yet.
    waiting = train[train["obs"] == 0].sort_values("final_date").groupby("camis").tail(1).copy()
    # Drop cycles still open at as_of (re-inspection not yet done) by requiring final before as_of, done above.
    waiting["elapsed"] = (as_of - waiting["final_date"]).dt.days
    out = {"as_of": str(as_of.date()), "restaurants_waiting": int(len(waiting))}
    for h in horizons:
        y = (waiting["next_init_date"].notna() & (waiting["next_init_date"] <= as_of + pd.Timedelta(days=h))).astype(int)
        # Posted rule: 'due' if the horizon overlaps the posted window or the window has already passed.
        lo = waiting["band"].map(lambda b: POSTED[b][0])
        rule = (waiting["elapsed"] + h >= lo).astype(float)
        # KM hazard per band, fit only on data visible at as_of.
        p_band = np.zeros(len(waiting))
        p_city = conditional_prob(train["dur"].to_numpy(), train["obs"].to_numpy(), waiting["elapsed"].to_numpy(), h)
        for band in POSTED:
            m = (waiting["band"] == band).to_numpy()
            t = train[train["band"] == band]
            p_band[m] = conditional_prob(t["dur"].to_numpy(), t["obs"].to_numpy(), waiting.loc[m, "elapsed"].to_numpy(), h)
        # KM per band x borough.
        p_bb = p_band.copy()
        for (band, boro), idx in waiting.groupby(["band", "boro"]).groups.items():
            t = train[(train["band"] == band) & (train["boro"] == boro)]
            if len(t) < 200:
                continue
            m = waiting.index.isin(idx)
            p_bb[m] = conditional_prob(t["dur"].to_numpy(), t["obs"].to_numpy(), waiting.loc[m, "elapsed"].to_numpy(), h)
        res = {"base_rate": round(float(y.mean()), 4)}
        k = int(round(0.1 * len(waiting)))
        for name, p in [("posted_rule", rule.to_numpy()), ("km_city", p_city), ("km_band", p_band), ("km_band_boro", p_bb)]:
            order = np.argsort(-p + np.random.default_rng(0).uniform(0, 1e-9, len(p)))
            res[name] = {
                "brier": round(float(np.mean((p - y) ** 2)), 4),
                "auc": round(auc(y, p), 4),
                "top10pct_hit_rate": round(float(y.to_numpy()[order[:k]].mean()), 4),
                "mean_pred": round(float(np.mean(p)), 4),
            }
        res["posted_rule"]["flagged_due"] = int(rule.sum())
        res["posted_rule"]["hit_rate_when_flagged"] = round(float(y[rule == 1].mean()), 4)
        res["posted_rule"]["hit_rate_when_not_flagged"] = round(float(y[rule == 0].mean()), 4)
        out[f"h{h}"] = res
        # Calibration of km_band_boro by decile.
        dec = pd.qcut(pd.Series(p_bb).rank(method="first"), 10, labels=False)
        out[f"h{h}_calibration"] = (
            pd.DataFrame({"dec": dec, "p": p_bb, "y": y.to_numpy()}).groupby("dec").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).round(4).reset_index().to_dict("records")
        )
    overdue = waiting[waiting["elapsed"] > waiting["band"].map(lambda b: POSTED[b][1])]
    out["overdue_vs_posted_window_end"] = {b: int((overdue["band"] == b).sum()) for b in POSTED}
    out["waiting_by_band"] = waiting["band"].value_counts().to_dict()
    return out


def main():
    c = load_cycles()
    (ROOT / "results").mkdir(exist_ok=True)
    tab = schedule_table(c)
    tab.to_csv(ROOT / "results" / "schedule_vs_posted.csv", index=False)
    print(tab.to_string(index=False))
    # Re-inspection lag for initials scoring 14+ (DOHMH sheet: re-inspection 7+ days after the initial).
    r = c[(c["init_score"] >= 14) & (c["init_date"] >= START) & c["re_date"].notna()]
    lag = (r["re_date"] - r["init_date"]).dt.days
    relag = {"n": int(len(r)), "p25": float(lag.quantile(0.25)), "median": float(lag.median()), "p75": float(lag.quantile(0.75)),
             "share_within_30d": round(float((lag <= 30).mean()), 4), "share_over_90d": round(float((lag > 90).mean()), 4)}
    print("re-inspection lag (days)", relag)
    bt = backtest(c)
    bt["reinspection_lag_days"] = relag
    (ROOT / "results" / "clock_backtest.json").write_text(json.dumps(bt, indent=2))
    for h in (30, 90):
        print(f"\nhorizon {h}d  base rate {bt[f'h{h}']['base_rate']}")
        for name in ["posted_rule", "km_city", "km_band", "km_band_boro"]:
            print(" ", name, bt[f"h{h}"][name])
    print("waiting", bt["restaurants_waiting"], bt["waiting_by_band"], "overdue", bt["overdue_vs_posted_window_end"])


if __name__ == "__main__":
    main()
