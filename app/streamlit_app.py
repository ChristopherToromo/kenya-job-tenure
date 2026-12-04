"""Kenya job tenure explorer (KCHS 2022).

Run: streamlit run app/streamlit_app.py
Only needs the JSON files in models/, not the survey data.
"""
import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

MODELS = Path(__file__).resolve().parents[1] / "models"
coef = json.loads((MODELS / "logit_coefficients.json").read_text())
curves = json.loads((MODELS / "new_hire_survival.json").read_text())
P = coef["params"]

st.set_page_config(page_title="Kenya job tenure", layout="centered")
st.title("How long do Kenyans stay in a job?")
st.write("Based on 6,575 paid employees in the KNBS Kenya Continuous Household Survey 2022.")

st.subheader("New hires still with their employer")
pick = st.multiselect("Compare", list(curves), default=["Formal (PAYE deducted)", "Informal (no PAYE)"])
if pick:
    chart = pd.DataFrame({k: pd.Series(curves[k]["share"], index=curves[k]["years"]) * 100 for k in pick}).loc[:20]
    st.line_chart(chart, x_label="Years since hire", y_label="Still with employer (%)")
    st.caption(" · ".join(f"{k}: median {curves[k]['median']:.1f} yrs" for k in pick))

st.subheader("Chance a worker like this is in a job under 12 months old")
c1, c2 = st.columns(2)
formality = c1.radio("PAYE deducted?", ["Informal (no PAYE)", "Formal (PAYE deducted)"])
contract = c2.selectbox("Contract", ["Verbal Agreement", "A Written Contract", "No Contract", "Not Stated"])
employer = c1.selectbox("Employer", ["Informal business (jua kali)", "Formal private company",
                                      "Government (incl. TSC, county, BOM)", "Private household (domestic)",
                                      "Small-scale farm", "NGO / faith-based / other"])
edu = c2.selectbox("Education", ["Primary or less", "Some secondary", "Completed secondary (KCSE)",
                                 "TVET / certificate / diploma", "University"], index=2)
age = c1.slider("Age", 15, 64, 28)
benefits = c2.slider("Employer benefits (e.g. pension, leave, medical)", 0, 6, 0)
union = c1.checkbox("Union member")
sex = c2.radio("Sex", ["Male", "Female"], horizontal=True)
area = c2.radio("Area", ["Rural", "Urban"], horizontal=True)


def term(name, level):
    for k, v in P.items():
        if k.startswith(f"C({name}") and k.endswith(f"[T.{level}]"):
            return v
    return 0.0


z = (P["Intercept"] + term("formality", formality) + term("contract", contract) + term("employer", employer)
     + term("edu", edu) + term("sex", sex) + term("urban_rural", area)
     + P["age_10y"] * (age - coef["age_centre"]) / coef["age_scale"] + P["union"] * union + P["benefits"] * benefits)
st.metric("Probability of being with this employer under 12 months", f"{1 / (1 + math.exp(-z)):.0%}")
st.caption("Survey-weighted logistic regression. Across all employees the share is 21%. "
           "Data: KNBS KCHS 2022 (KeNADA catalogue 131).")
