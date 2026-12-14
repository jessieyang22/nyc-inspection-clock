import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import clock  # noqa: E402
import prep  # noqa: E402
import repeat  # noqa: E402


def test_band_edges():
    assert prep.band(0) == "0-13" and prep.band(13) == "0-13"
    assert prep.band(14) == "14-27" and prep.band(27) == "14-27"
    assert prep.band(28) == "28+"


def test_km_no_censoring_matches_empirical():
    d = np.array([10, 20, 30, 40])
    s = clock.km(d, np.ones(4, int), np.array([0, 10, 25, 40]))
    assert np.allclose(s, [1.0, 0.75, 0.5, 0.0])


def test_km_censoring():
    # Two events, one censored at 15: S(20) = (1 - 1/3) * (1 - 1/1)
    d = np.array([10, 15, 20])
    s = clock.km(d, np.array([1, 0, 1]), np.array([12, 20]))
    assert np.allclose(s, [2 / 3, 0.0])


def test_conditional_prob():
    d = np.arange(1, 101)
    p = clock.conditional_prob(d, np.ones(100, int), np.array([50]), 10)
    assert abs(p[0] - 0.2) < 1e-9  # 10 of the 50 still waiting at day 50


def test_build_cycles_uses_higher_score_and_links_next():
    raw = pd.DataFrame(
        {
            "camis": ["1"] * 4,
            "inspection_date": ["2024-01-01", "2024-03-01", "2024-09-01", "2025-09-01"],
            "inspection_type": [
                "Cycle Inspection / Initial Inspection",
                "Cycle Inspection / Re-inspection",
                "Cycle Inspection / Initial Inspection",
                "Cycle Inspection / Initial Inspection",
            ],
            "score": ["20", "30", "10", "5"],
            "violation_code": ["02B", "04L", "10F", "10F"],
            "cuisine_description": ["Pizza"] * 4,
            "boro": ["Brooklyn"] * 4,
            "action": ["Violations were cited"] * 4,
        }
    )
    cyc = prep.build_cycles(prep.load_inspections(raw))
    first = cyc.iloc[0]
    assert first["cycle_score"] == 30 and first["band"] == "28+"
    assert str(first["last_date"].date()) == "2024-03-01"
    assert first["next_codes"] == "10F"
    assert cyc.iloc[1]["band"] == "0-13"


def test_rankers_return_k_distinct_codes():
    df = pd.DataFrame(
        {
            "prev": [{"A", "B"}, {"C"}, {"A"}, {"D", "E"}, {"F"}, {"A", "C"}],
            "next": [{"A"}, {"C", "B"}, {"A", "D"}, {"E", "F"}, {"G"}, {"B"}],
            "cuisine": ["x", "x", "y", "y", "x", "y"],
        }
    )
    model = repeat.fit(df)
    for m in ["citywide", "cuisine", "history", "blend"]:
        top = repeat.rank(model, {"A"}, "x", m)
        assert len(top) == len(set(top)) == 5
    assert repeat.rank(model, {"A"}, "x", "history")[0] == "A"
