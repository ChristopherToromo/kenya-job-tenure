# How long do Kenyans stay in a job?

Survival analysis of employer tenure for 6,575 paid employees (about 5.5 million workers once weighted) in the **KNBS Kenya Continuous Household Survey 2022**. It is the labour-market version of a customer-retention problem: the employer is the product, and leaving is churn.

![New-hire survival by type of employer](reports/figures/03_new_hire_survival_by_employer.png)

## Key findings

- **About 1 in 5 employees (21%, 95% CI 19.5–23.2%) joined their employer less than a year ago.** The median employee has been in their job 3.75 years.
- **Half of new hires leave within about 1.6–1.9 years** (steady-state estimate, and with 3% labour-force growth).
- **Formal jobs keep people far longer.** Where PAYE is deducted, the median new hire stays about 7.6 years. Without PAYE it is 1.1 years.
- **Government keeps 97% of new hires past year one** (median about 9 years). Formal private companies keep 66% (median 3.3 years), jua kali businesses 51% (1.1 years), and private households 43% (0.9 years).
- **Construction (33%) and domestic work (38%) have the most short-tenure staff. Public administration has the fewest (4%).** Among 15–24 year olds, 46% are in a job less than a year old.
- **What predicts stability, all else equal (survey-weighted logistic regression):**

  | Factor | Odds ratio for being in a job under 12 months | p |
  |---|---|---|
  | Each extra 10 years of age | 0.58 | <0.001 |
  | Union member | 0.55 | 0.021 |
  | Each extra employer benefit (leave, pension, medical...) | 0.82 | 0.004 |
  | Completed secondary (KCSE) vs primary | 0.73 | 0.009 |
  | No contract vs verbal agreement | 0.56 | <0.001 |

  Once benefits are in the model, PAYE status on its own is no longer significant. Benefits carry the formality effect.
- **Predictability:** grouped 5-fold CV AUC is 0.71 (logistic) and 0.73 (LightGBM). Traits flag short tenure moderately, not precisely.

## End-to-end process

| Step | What was done | Where |
|---|---|---|
| 1. Question | How long do new hires stay, and who stays longest? | this README |
| 2. Data | KCHS 2022 individual microdata, KeNADA catalogue 131; SHA-256 checked on load | `src/config.py`, `src/data.py` |
| 3. Cleaning | Paid employees aged 15–64; tenure from start month/year to mid-quarter interview; implausible tenures dropped | `src/data.py` |
| 4. Exploration | Weighted tenure distribution, heaping at round years | figure 01 |
| 5. Survival estimation | Steady-state renewal estimator S(t)=g(t)/g(0), growth correction, heaping smoothing, isotonic fit | `src/analysis.py`, figures 02–03 |
| 6. Drivers | Weighted shares with cluster-bootstrap CIs; weighted logit with cluster-robust SEs | figures 04a–c, 05 |
| 7. Predictive check | Logistic regression vs LightGBM, GroupKFold by survey cluster | `reports/metrics.json` |
| 8. Communicate | Notebook, Streamlit app, this README | `notebooks/`, `app/` |

### Sample flow

| Step | Rows |
|---|---|
| All individuals | 71,239 |
| Paid employees | 6,949 |
| Aged 15–64 | 6,622 |
| With start date and weight | 6,616 |
| Plausible tenure (tenure ≤ age − 10) | 6,575 |

## Method note: from elapsed to completed tenure

The survey records how long each person has been in their current job so far, not how long jobs last. If hiring is roughly steady, the share of workers with elapsed tenure *t* is proportional to the share of new hires who survive to *t*, so S(t) = g(t)/g(0). A growing workforce has more recent hires, so g(t) is multiplied by e^{rt} to check sensitivity. People round their start year (2000, 2010, 2015, 2020), so g is averaged within 5-year bands and the curve is forced to be non-increasing.

## Limits

- One cross-section, not a panel. Completed tenure is estimated, not observed.
- The steady-state assumption fails if hiring jumped or collapsed (for example in 2020).
- Only people currently employed are in the sample; spells that ended in unemployment are seen only through their absence.
- Start dates are self-reported and heaped.

## Run it

```bash
pip install -r requirements.txt
# put individuals_microdata.dta in data/raw/ (see below)
python -m src.pipeline        # figures, models/*.json, reports/metrics.json
pytest -q
streamlit run app/streamlit_app.py
```

The app reads only `models/*.json`, so it deploys on Streamlit Community Cloud without the survey data: set the main file to `app/streamlit_app.py`.

## Getting the data

Register at the KNBS Kenya National Data Archive (KeNADA, statistics.knbs.or.ke/nada), request **Kenya Continuous Household Survey 2022** (catalogue 131) and download the Stata individual file. The microdata is licensed by KNBS and is not included here.

## Project layout

```
src/        config, data loading, analysis, plots, pipeline
app/        Streamlit app
notebooks/  executed 8-step notebook
models/     survival curves and logit coefficients (JSON)
reports/    metrics.json and figures
tests/      pytest
```
