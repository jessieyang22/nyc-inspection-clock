# nyc-inspection-clock

When will a New York City restaurant's next health inspection actually come, and what will it most likely be cited for? This repo measures both on the city's public inspection data and backtests a simple forecast for each.

## Why this exists

[Marble](https://www.ycombinator.com/companies/joinmarble) (YC S26, New York) builds an AI operating system for the restaurant back-of-house. It covers inventory, item-level demand forecasting, ordering, prep sheets, scheduling, invoices, and a proactive assistant, Remy, that flags issues and drafts next steps ([joinmarble.ai](https://joinmarble.ai/), [YC launch post](https://www.ycombinator.com/launches/SAL-marble-the-autonomous-back-of-house-for-restaurants)). Many of its listed customers are NYC restaurants.

Health inspections are unannounced, and a bad one costs a NYC restaurant a B or C card in the window. An operator can't know the date, but they can know the odds, and they can know which items to check first. That felt like a natural thing for a back-of-house assistant to flag. This repo is an independent exercise on public data. It does not use or test Marble's product.

## Data

[DOHMH New York City Restaurant Inspection Results](https://data.cityofnewyork.us/Health/DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j) (NYC Open Data, dataset 43nn-pn8j), pulled 2026-12-14. 294,962 violation rows. Last inspection date in the pull is 2026-12-10. The dataset keeps about three years of history per restaurant, so the analysis starts at 2023-01-01.

After collapsing to one row per inspection there are 92,723 inspections and 56,889 graded cycles at 26,923 restaurants.

The posted schedule comes from two city sources.

- [24 RCNY Chapter 23, §23-04](https://www.nyc.gov/assets/doh/downloads/pdf/about/healthcode/health-code-chapter23.pdf). An establishment scoring 14 to 27 points gets its next initial inspection 150 to 210 days after the re-inspection. One scoring 28 or more gets it 90 to 150 days after the cycle's final inspection. §23-03(a) says the department, "whenever practicable," runs a cycle at least annually.
- The DOHMH [inspection cycle sheet](https://home4.nyc.gov/assets/doh/downloads/pdf/rii/inspection-cycle-overview.pdf) gives 11 to 13 months for a 0 to 13 point cycle. I use 335 to 396 days.

## What I built

- `src/prep.py` collapses violation rows into inspections and links each graded cycle (cycle or pre-permit initial inspection) to its re-inspection, its final inspection, and the next cycle's initial inspection. The cycle score is the higher of the initial and re-inspection score, as in §23-04.
- `src/clock.py` measures days from each cycle's final inspection to the next initial with Kaplan-Meier curves, so restaurants still waiting at the cutoff count as censored rather than dropped. It then backtests a "will I be inspected in the next 30 / 90 days" forecast as of 2025-12-01, using only data visible on that date, and scores it on what happened next.
  - Posted rule. Flag a restaurant as due if the horizon reaches the posted window or the window has passed.
  - Empirical clock. The Kaplan-Meier conditional hazard P(inspected in the next h days given no inspection yet), fit citywide, by score band, or by band and borough.
- `src/repeat.py` builds a 5-item prep checklist. It pairs consecutive initial inspections at the same restaurant (7,983 train pairs with the next initial before 2025-07-01, 20,605 test pairs after) and checks how many of the codes actually cited next time land in the top 5.
- `src/predict.py <CAMIS>` prints the clock and the checklist for one restaurant.

## Results

**1. The posted schedule doesn't describe when inspections happen.** Days from a cycle's final inspection to the next initial inspection (Kaplan-Meier, all cohorts since 2023, `results/schedule_vs_posted.csv`).

| Cycle score | Cycles | Posted window (days) | Median actual (days) | 25th to 75th pct (days) | Inspected by end of posted window |
|---|---|---|---|---|---|
| 0-13 (A) | 32,176 | 335-396 | 511 | 448-583 | 13.1% |
| 14-27 | 11,309 | 150-210 | 475 | 373-554 | 10.1% |
| 28+ | 12,254 | 90-150 | 462 | 270-548 | 12.2% |

The posted rule spreads the bands about 8 months apart (a 28+ cycle should come back about 245 days sooner than an A). In the data the medians sit 49 days apart. The 2025 cohort of 28+ cycles is the one group moving toward the rule, with 20.1% inspected by day 150 vs 3.5% for the 2023 cohort.

Re-inspections are slow too. For initial inspections scoring 14 or more, the median wait to the re-inspection was 107 days (25th to 75th percentile 49 to 199 days, 16,679 re-inspections). Only 10.2% came within 30 days.

**2. An empirical clock flags the right restaurants about 3 times as often.** As of 2025-12-01, 20,620 restaurants were waiting for their next initial inspection. 5.6% got one within 30 days and 15.7% within 90 days (`results/clock_backtest.json`).

| Model | 30-day AUC | 30-day Brier | 30-day hit rate, top 10% flagged | 90-day AUC | 90-day hit rate, top 10% flagged |
|---|---|---|---|---|---|
| Posted rule (due / not due) | 0.722 | 0.507 | 9.2% | 0.679 | 22.9% |
| Kaplan-Meier, citywide | 0.841 | 0.045 | 26.4% | 0.821 | 60.2% |
| Kaplan-Meier, by score band | 0.873 | 0.045 | 27.3% | 0.855 | 57.3% |
| Kaplan-Meier, band x borough | 0.874 | 0.045 | 28.3% | 0.855 | 55.7% |

The posted rule flags 11,556 restaurants as due within 30 days and 9.7% of them were inspected. The band-by-borough clock's top decile predicted 54.6% at 90 days and 55.7% happened. Its middle deciles ran 2 to 5 points high (calibration table in the JSON). The rule's Brier score is high because it says 0 or 1. Its AUC is the fairer comparison.

**3. A prep checklist should start from what most restaurants get cited for, then add what this one got last time.** Test pairs, top-5 ranked codes vs codes cited at the next initial inspection (`results/repeat_backtest.json`). The average next inspection cited 3.42 codes.

| Ranker | Recall at 5 | Precision at 5 | At least one hit |
|---|---|---|---|
| Citywide top 5 | 49.4% | 31.5% | 87.3% |
| Cuisine top 5 | 51.0% | 32.5% | 88.3% |
| Last time's codes first | 46.9% | 29.9% | 84.6% |
| Blend (repeat rate if cited last time, else cuisine rate) | 52.1% | 33.1% | 88.9% |

Re-checking only last time's list does worse than the citywide top 5. Some codes repeat strongly though (`results/repeat_rates.csv`, train pairs). A restaurant cited for hot food below 140°F (02B) had a 37.7% chance of the same citation next time vs 13.8% for one that wasn't. For mice (04L) it was 32.7% vs 12.8%. For a manager without a Food Protection Certificate (04A) it was 29.4% vs 6.4%. 62.5% of test pairs repeated at least one code.

## How to run

```
pip install -r requirements.txt
./run.sh                      # fetch (~170 MB), prep (~1 min), clock, checklist, tests
python3 src/predict.py <CAMIS> # one restaurant, as of the last date in the data
```

Sample `predict.py` output for a Manhattan restaurant (CAMIS left out):

```
Last cycle score 27 (band 14-27), final inspection 2026-03-26, 259 days ago as of 2026-12-10
Posted window for the next initial: 150-210 days after the final inspection (past it)
Chance of an initial inspection in the next 30 days: 3%
Chance of an initial inspection in the next 90 days: 7%
Typical (median) gap for this band and borough: 492 days
Prep checklist (most likely codes next time):
  10F [cited last time]: Non-food contact surface or equipment made of unacceptable material, not kept clean...
  02G [cited last time]: Cold TCS food item held above 41 °F...
  06D: Food contact surface not properly washed, rinsed and sanitized after each use...
  08A: Establishment is not free of harborage or conditions conducive to rodents, insects or other pests.
  10B: Anti-siphonage or back-flow prevention device not provided where required...
```

`tests/` checks the Kaplan-Meier math, the cycle linking and score rule on a synthetic restaurant, and the rankers.

## Limits

- The dataset keeps about three years per restaurant and may not list every restaurant that closed. A restaurant that closed and stays in the data is treated as still waiting (censored at the cutoff), which pushes the median gaps up somewhat.
- Only cycle and pre-permit inspections count as cycle starts. §23-04(b) lets the department start a new cycle early after complaints or closures, and §23-04(a)(3) sets 60 to 120 days after a reopening. I don't model complaints or closures separately.
- One backtest date (2025-12-01). The clock is a survival curve by band and borough. It knows nothing about inspector staffing, complaints, or neighborhood sweeps, which a model with Marble's own data (or 311 complaints) could add.
- The checklist uses violation codes only. It doesn't know about menu, equipment, or anything a restaurant's own temperature logs and counts would show.
- Aggregate results only. No per-restaurant output is committed.
