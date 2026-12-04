import numpy as np
import pandas as pd

from src import analysis, config, data


def test_tenure_months_uses_mid_quarter_and_floors_at_zero():
    m = data.tenure_months([2021, 2022, 2022], [2, 1, 12], [1, 1, 1])  # Q1 interview = Feb 2022
    assert m.tolist() == [12, 1, 0]


def test_employer_grouping():
    assert data.employer_type("NATIONAL GOVERNMENT TEACHERS SERVICE COMMISSION (TSC)").startswith("Government")
    assert data.employer_type("INFORMAL SECTOR ‘JUA KALI’ (EMPLOYED)") == "Informal business (jua kali)"
    assert data.employer_type("INDIVIDUAL/PRIVATE HOUSEHOLD") == "Private household (domestic)"


def test_industry_keywords():
    assert data.industry(" construction of buildings") == "Construction"
    assert data.industry(" activities of households as employers of domestic personnel") == "Domestic work"
    assert data.industry(" growing of beverage crops") == "Agriculture"


def _toy(years, weights=None):
    return pd.DataFrame({"tenure_years": years, config.WEIGHT: weights or [1.0] * len(years),
                         config.CLUSTER: range(len(years)), config.TARGET: [int(y < 1) for y in years]})


def test_steady_state_curve_is_one_at_zero_and_non_increasing():
    rng = np.random.default_rng(0)
    s = analysis.steady_state_survival(_toy(list(rng.exponential(3, 2000))), max_years=20)
    assert s.iloc[0] == 1.0 and (np.diff(s.values) <= 1e-12).all()


def test_steady_state_recovers_exponential_median():
    # With steady hiring and exponential job lengths, elapsed tenure is also exponential
    rng = np.random.default_rng(1)
    s = analysis.steady_state_survival(_toy(list(rng.exponential(4, 20000))), max_years=30)
    assert abs(analysis.median_from_curve(s) - 4 * np.log(2)) < 0.6


def test_weighted_quantile():
    assert analysis.wquantile([1, 2, 3], [1, 1, 10], 0.5) == 3
