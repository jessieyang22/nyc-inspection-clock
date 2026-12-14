"""Prep checklist: which violation codes will a restaurant most likely be cited for at its next initial inspection?

Pairs consecutive cycle initial inspections at the same restaurant. Ranks the ~100 violation codes for each
restaurant and checks how many of the codes actually cited next time land in the top 5.

Rankers (all fit on train pairs only):
  citywide   - the 5 most common codes citywide
  cuisine    - most common codes for the restaurant's cuisine
  history    - codes the restaurant got last time first (ordered by repeat rate), then citywide
  blend      - per code, P(next | cited last time) if it was cited last time, else P(next | not cited) by cuisine
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = pd.Timestamp("2025-07-01")  # pairs whose next initial is before this train, on/after test
K = 5


def load_pairs(path=ROOT / "data" / "cycles.csv"):
    c = pd.read_csv(path, parse_dates=["init_date", "next_init_date"], dtype={"camis": str})
    c = c[c["next_init_date"].notna() & (c["init_date"] >= "2023-01-01")].copy()
    c["prev"] = c["codes"].fillna("").str.split().apply(set)
    c["next"] = c["next_codes"].fillna("").str.split().apply(set)
    c = c[c["next"].apply(len) > 0]
    c["cuisine"] = c["cuisine"].fillna("Unknown")
    return c


def fit(train: pd.DataFrame):
    n = len(train)
    city = Counter(code for s in train["next"] for code in s)
    codes = sorted(city)
    had = Counter(code for s in train["prev"] for code in s)
    had_and_next = Counter(code for p, q in zip(train["prev"], train["next"]) for code in p & q)
    p1 = {k: (had_and_next[k] + 1) / (had[k] + 2) for k in codes}  # P(next | cited last time), Laplace
    # P(next | not cited last time) by cuisine, shrunk toward citywide.
    p0_city = {k: (city[k] - had_and_next[k] + 1) / (n - had[k] + 2) for k in codes}
    p0_cui = defaultdict(dict)
    for cui, g in train.groupby("cuisine"):
        m = len(g)
        cnt = Counter(code for p, q in zip(g["prev"], g["next"]) for code in q - p)
        lacks = Counter()
        for p in g["prev"]:
            for k in codes:
                if k not in p:
                    lacks[k] += 1
        for k in codes:
            prior = 50
            p0_cui[cui][k] = (cnt[k] + prior * p0_city[k]) / (lacks[k] + prior)
    cui_top = {cui: [k for k, _ in Counter(code for s in g["next"] for code in s).most_common(K)] for cui, g in train.groupby("cuisine")}
    return dict(codes=codes, city=city, p1=p1, p0_city=p0_city, p0_cui=p0_cui, cui_top=cui_top)


def rank(model, prev: set, cuisine: str, method: str):
    city_order = [k for k, _ in model["city"].most_common()]
    if method == "citywide":
        return city_order[:K]
    if method == "cuisine":
        top = model["cui_top"].get(cuisine, [])
        return (top + [k for k in city_order if k not in top])[:K]
    if method == "history":
        mine = sorted([k for k in prev if k in model["p1"]], key=lambda k: -model["p1"][k])
        return (mine + [k for k in city_order if k not in mine])[:K]
    if method == "blend":
        p0 = model["p0_cui"].get(cuisine, model["p0_city"])
        score = {k: (model["p1"][k] if k in prev else p0.get(k, model["p0_city"][k])) for k in model["codes"]}
        return sorted(score, key=lambda k: -score[k])[:K]
    raise ValueError(method)


def evaluate(model, test: pd.DataFrame):
    out = {}
    for method in ["citywide", "cuisine", "history", "blend"]:
        rec, prec, hit = [], [], []
        for prev, nxt, cui in zip(test["prev"], test["next"], test["cuisine"]):
            top = set(rank(model, prev, cui, method))
            inter = len(top & nxt)
            rec.append(inter / len(nxt))
            prec.append(inter / K)
            hit.append(inter > 0)
        out[method] = dict(recall_at_5=round(float(np.mean(rec)), 4), precision_at_5=round(float(np.mean(prec)), 4), any_hit_at_5=round(float(np.mean(hit)), 4))
    return out


def repeat_table(model, train, min_had=500):
    rows = []
    n = len(train)
    for k in model["codes"]:
        had = sum(k in p for p in train["prev"])
        if had < min_had:
            continue
        rows.append(dict(code=k, cited_prior=had, p_next_if_cited=round(model["p1"][k], 3), p_next_if_not=round(model["p0_city"][k], 3), lift=round(model["p1"][k] / model["p0_city"][k], 2)))
    return pd.DataFrame(rows).sort_values("lift", ascending=False)


def main():
    pairs = load_pairs()
    train, test = pairs[pairs["next_init_date"] < SPLIT], pairs[pairs["next_init_date"] >= SPLIT]
    model = fit(train)
    res = evaluate(model, test)
    res["n_train_pairs"], res["n_test_pairs"] = int(len(train)), int(len(test))
    res["mean_codes_next"] = round(float(test["next"].apply(len).mean()), 2)
    res["repeat_any_code"] = round(float(np.mean([len(p & q) > 0 for p, q in zip(test["prev"], test["next"])])), 4)
    tab = repeat_table(model, train)
    raw = pd.read_csv(ROOT / "data" / "raw.csv", dtype=str, usecols=["violation_code", "violation_description"]).dropna()
    desc = raw.groupby("violation_code")["violation_description"].first().str.slice(0, 110)
    tab["description"] = tab["code"].map(desc)
    tab.to_csv(ROOT / "results" / "repeat_rates.csv", index=False)
    (ROOT / "results" / "repeat_backtest.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(tab.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
