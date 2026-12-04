"""Steps 3-6 - Weighted tenure statistics, steady-state survival of new hires, models and CV."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def wshare(df, col=config.TARGET) -> float:
    return float(np.average(df[col], weights=df[config.WEIGHT]))


def wquantile(x, w, q: float) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])


def cluster_bootstrap(df, col=config.TARGET, reps: int = 400, seed: int = config.RANDOM_STATE):
    """95% CI for a weighted share, resampling whole survey clusters (fast: per-cluster sums)."""
    rng = np.random.default_rng(seed)
    g = df.assign(_wy=df[col] * df[config.WEIGHT]).groupby(config.CLUSTER)[["_wy", config.WEIGHT]].sum()
    wy, ww = g["_wy"].to_numpy(), g[config.WEIGHT].to_numpy()
    idx = rng.integers(0, len(g), (reps, len(g)))
    est = wy[idx].sum(1) / ww[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def group_table(df, by, order=None) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(by, observed=True):
        lo, hi = cluster_bootstrap(g)
        rows.append({by: str(k), "short_share": wshare(g), "lo": lo, "hi": hi,
                     "median_years": wquantile(g["tenure_years"], g[config.WEIGHT], 0.5), "n": len(g)})
    t = pd.DataFrame(rows).set_index(by)
    return t.loc[[str(o) for o in order if str(o) in t.index]] if order is not None else t


def elapsed_curve(df, years=np.arange(0, 31)) -> pd.Series:
    """Share of current employees who have been with their employer at least t years."""
    t, w = df["tenure_years"].to_numpy(), df[config.WEIGHT].to_numpy()
    return pd.Series([w[t >= y].sum() / w.sum() for y in years], index=years)


def steady_state_survival(df, max_years: int = 30, growth: float = 0.0) -> pd.Series:
    """Estimated share of NEW HIRES still with the same employer after t years.

    Renewal theory: if hiring is roughly steady, the share of today's workers whose job started
    t years ago is proportional to the share of hires that last at least t years. So the
    distribution of *elapsed* tenure g(t) gives the survival curve of *completed* tenure:
        S(t) = g(t) / g(0)
    If hiring grows at rate r a year, older cohorts were smaller, so S(t) = g(t) e^{rt} / g(0).
    """
    t = np.floor(df["tenure_years"].to_numpy()).astype(int)
    w = df[config.WEIGHT].to_numpy()
    g = np.array([w[t == k].sum() for k in range(max_years + 1)]) / w.sum()
    # People round start years to 2000, 2010, 2015 and 2020, piling tenure onto 22, 12, 7 and 2 years.
    # Averaging g within 5-year bands from year 3 on spreads each heap across its neighbours.
    # Each band's average is placed at its midpoint and the curve is interpolated between points.
    xs, ys = [0, 1, 2], list(g[:3])
    for lo in range(3, max_years + 1, 5):
        band = g[lo:min(lo + 5, max_years + 1)]
        xs.append(lo + (len(band) - 1) / 2)
        ys.append(band.mean())
    g = np.interp(np.arange(max_years + 1), xs, ys)
    s = g * np.exp(growth * (np.arange(max_years + 1) + 0.5)) / (g[0] * np.exp(growth * 0.5))
    # Recall heaping (people round start years to 2000, 2010, 2015...) makes g(t) bumpy. A survival
    # curve can't rise, so fit the closest non-increasing curve (isotonic regression / PAVA).
    from sklearn.isotonic import IsotonicRegression

    k = np.arange(max_years + 1)
    s = IsotonicRegression(increasing=False, y_min=0, y_max=1).fit_transform(k, np.clip(s, 0, 1))
    s[0] = 1.0
    return pd.Series(s, index=k)


def median_from_curve(s: pd.Series) -> float:
    """Years at which the curve crosses 50%, interpolated between yearly points."""
    v, t = s.to_numpy(), s.index.to_numpy(dtype=float)
    below = np.where(v < 0.5)[0]
    if not len(below):
        return float("inf")
    i = below[0]
    return float(t[i - 1] + (v[i - 1] - 0.5) / (v[i - 1] - v[i]) * (t[i] - t[i - 1]))


def odds_ratio_model(df):
    """Survey-weighted logistic regression for short tenure (< 12 months), cluster-robust errors."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = df[df["education"].notna()].copy()
    d["w"] = d[config.WEIGHT] / d[config.WEIGHT].mean()
    d["edu"] = d["education"].astype(str)
    d["age_10y"] = (d["age"] - 35) / 10
    formula = (f'{config.TARGET} ~ C(formality, Treatment("Informal (no PAYE)")) '
               '+ C(contract, Treatment("Verbal Agreement")) '
               '+ C(employer, Treatment("Informal business (jua kali)")) '
               '+ C(edu, Treatment("Primary or less")) + C(sex, Treatment("Male")) + age_10y '
               '+ union + benefits + C(urban_rural, Treatment("Rural"))')
    fit = smf.glm(formula, data=d, family=sm.families.Binomial(), var_weights=d["w"]).fit(
        cov_type="cluster", cov_kwds={"groups": d[config.CLUSTER].astype("category").cat.codes})
    ci = fit.conf_int()
    t = pd.DataFrame({"odds_ratio": np.exp(fit.params), "lower_95": np.exp(ci[0]), "upper_95": np.exp(ci[1]),
                      "p": fit.pvalues}).drop(index="Intercept")
    t.index = [_nice(i) for i in t.index]
    return fit, t


def _nice(term: str) -> str:
    names = {"age_10y": "Age (+10 years)", "union": "Union member", "benefits": "Each extra employer benefit"}
    if term in names:
        return names[term]
    for p, label in [("formality", "Formality"), ("contract", "Contract"), ("employer", "Employer"),
                     ("edu", "Education"), ("sex", "Sex"), ("urban_rural", "Area")]:
        if term.startswith(f"C({p}"):
            return f"{label}: {term.split('[T.')[1].rstrip(']')}"
    return term


FEATURES_CAT = ["formality", "contract", "employer", "industry", "firm_size", "education", "sex", "urban_rural", "region"]
FEATURES_NUM = ["age", "union", "benefits"]


def predictability(df) -> dict:
    """Cluster-grouped CV ROC-AUC for predicting short tenure from job and worker characteristics."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = pd.get_dummies(df[FEATURES_CAT].astype(str), drop_first=True).assign(**{c: df[c] for c in FEATURES_NUM}).astype(float)
    X.columns = [f"f{i}" for i in range(X.shape[1])]  # LightGBM rejects some characters in names
    y, groups, w = df[config.TARGET].to_numpy(), df[config.CLUSTER].to_numpy(), df[config.WEIGHT].to_numpy()
    out = {}
    for name, make in [("logistic_regression", lambda: LogisticRegression(max_iter=4000, C=0.3)),
                       ("lightgbm", lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                                               min_child_samples=40, verbose=-1,
                                                               random_state=config.RANDOM_STATE))]:
        p = np.zeros(len(df))
        for tr, te in GroupKFold(config.CV_FOLDS).split(X, y, groups):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            if name == "logistic_regression":
                mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
                Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            p[te] = make().fit(Xtr, y[tr], sample_weight=w[tr] / w.mean()).predict_proba(Xte)[:, 1]
        out[name] = round(float(roc_auc_score(y, p)), 3)
    return out
