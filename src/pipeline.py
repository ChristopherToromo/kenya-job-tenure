"""Run the whole project end to end: python -m src.pipeline"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import analysis, config, data, plots


def curve_with_median(df, growth=0.0):
    s = analysis.steady_state_survival(df, growth=growth)
    s.attrs["median"] = analysis.median_from_curve(s)
    return s


def main() -> dict:
    # Step 2: data
    df, steps = data.load_employees()
    w = df[config.WEIGHT]
    results = {"sample_flow": steps,
               "employees_represented_millions": round(float(w.sum()) / 1e6, 2),
               "start_month_known_share": round(float(df["start_month_known"].mean()), 3)}

    # Step 3: how long have people been with their employer?
    s_all = curve_with_median(df)
    s_growth = curve_with_median(df, growth=config.LABOUR_FORCE_GROWTH)
    results["tenure"] = {
        "short_share": round(analysis.wshare(df), 3),
        "short_share_ci": [round(x, 3) for x in analysis.cluster_bootstrap(df)],
        "median_elapsed_years": round(analysis.wquantile(df["tenure_years"], w, 0.5), 2),
        "share_10_years_plus": round(float(np.average(df["tenure_years"] >= 10, weights=w)), 3),
        "new_hires_still_there": {f"{y}y": round(float(s_all[y]), 3) for y in (1, 2, 5, 10)},
        "median_completed_years_steady_state": s_all.attrs["median"],
        "median_completed_years_with_3pct_growth": s_growth.attrs["median"],
    }
    plots.tenure_histogram(df)

    # Steady-state "survival of new hires" by job type
    by_formal = {k: curve_with_median(g) for k, g in df.groupby("formality")}
    by_formal = dict(sorted(by_formal.items(), key=lambda kv: kv[0].startswith("Informal")))
    plots.hire_survival(by_formal, "Formal jobs keep new hires far longer", "02_new_hire_survival_formal_informal.png")
    emp_keep = ["Government (incl. TSC, county, BOM)", "Formal private company",
                "Informal business (jua kali)", "Private household (domestic)"]
    by_emp = {k: curve_with_median(df[df["employer"] == k]) for k in emp_keep}
    plots.hire_survival(by_emp, "New-hire survival by type of employer", "03_new_hire_survival_by_employer.png")
    results["new_hire_survival"] = {
        name: {k: {"still_after_1y": round(float(s[1]), 3), "still_after_5y": round(float(s[5]), 3),
                   "median_years": s.attrs["median"]} for k, s in curves.items()}
        for name, curves in [("formality", by_formal), ("employer", by_emp)]}

    # Step 4: group comparisons
    df = df.assign(age_group=pd.cut(df["age"], [14, 24, 34, 44, 54, 64], labels=["15-24", "25-34", "35-44", "45-54", "55-64"]))
    job = {"Formality": analysis.group_table(df, "formality"),
           "Contract": analysis.group_table(df, "contract", ["A Written Contract", "Verbal Agreement", "No Contract", "Not Stated"]),
           "Employer": analysis.group_table(df, "employer").sort_values("short_share")}
    person = {"Education": analysis.group_table(df, "education", data.EDUCATION_ORDER),
              "Sex": analysis.group_table(df, "sex"),
              "Age": analysis.group_table(df, "age_group", ["15-24", "25-34", "35-44", "45-54", "55-64"]),
              "Area": analysis.group_table(df, "urban_rural")}
    ind = {"Industry": analysis.group_table(df, "industry").sort_values("short_share")}
    plots.group_dots(job, "04a_short_tenure_by_job.png", "Short tenure by type of job")
    plots.group_dots(person, "04b_short_tenure_by_person.png", "Short tenure by worker characteristics")
    plots.group_dots(ind, "04c_short_tenure_by_industry.png", "Short tenure by industry")
    results["short_share_by_group"] = {k: t["short_share"].round(3).to_dict() for k, t in {**job, **person, **ind}.items()}
    results["median_years_by_group"] = {k: t["median_years"].round(2).to_dict() for k, t in {**job, **person, **ind}.items()}

    # Step 5: model
    fit, ors = analysis.odds_ratio_model(df)
    results["odds_ratios"] = ors.round(3).to_dict(orient="index")
    plots.odds_ratios(ors)

    # Step 6: predictability
    results["predictability_cv_auc"] = analysis.predictability(df)

    # Step 8: small artefacts for the app
    config.MODEL_DIR.mkdir(exist_ok=True)
    (config.MODEL_DIR / "logit_coefficients.json").write_text(json.dumps(
        {"params": fit.params.round(6).to_dict(), "age_centre": 35, "age_scale": 10}, indent=2))
    curves = {"All employees": s_all, **by_formal, **by_emp}
    (config.MODEL_DIR / "new_hire_survival.json").write_text(json.dumps(
        {k: {"years": s.index.tolist(), "share": s.round(4).tolist(), "median": s.attrs["median"]} for k, s in curves.items()}, indent=2))
    config.METRICS_FILE.write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=str))
