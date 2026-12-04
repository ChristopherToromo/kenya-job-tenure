"""Step 2 - Data: paid employees in KCHS 2022 and how long they have been with their employer.

The raw file needs a free KeNADA login, so it isn't in this repo. See README.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src import config

LABELLED = ["county", "clid", "resid", "b04", "c08", "qrt", "d13_primary", "d24", "d25", "d26_months",
            "d46", "d47_type", "d50", "d34", "d23_isic", "annual_indweight_labour",
            "d45_1", "d45_2", "d45_3", "d45_4", "d45_5", "d45_6"]
NUMERIC = ["b05_years", "d26_year"]

REGIONS = {
    "Nairobi": ["Nairobi"],
    "Central": ["Nyandarua", "Nyeri", "Kirinyaga", "Murang'a", "Kiambu"],
    "Coast": ["Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita Taveta"],
    "Eastern": ["Marsabit", "Isiolo", "Meru", "Tharaka Nithi", "Embu", "Kitui", "Machakos", "Makueni"],
    "North Eastern": ["Garissa", "Wajir", "Mandera"],
    "Nyanza": ["Siaya", "Kisumu", "Homa Bay", "Migori", "Kisii", "Nyamira"],
    "Rift Valley": ["Turkana", "West Pokot", "Samburu", "Trans Nzoia", "Uasin Gishu", "Elgeyo Marakwet", "Nandi",
                    "Baringo", "Laikipia", "Nakuru", "Narok", "Kajiado", "Kericho", "Bomet"],
    "Western": ["Kakamega", "Vihiga", "Bungoma", "Busia"],
}
COUNTY_TO_REGION = {c: r for r, cs in REGIONS.items() for c in cs}
EDUCATION_ORDER = ["Primary or less", "Some secondary", "Completed secondary (KCSE)",
                   "TVET / certificate / diploma", "University"]
MONTHS = {m: i + 1 for i, m in enumerate(["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
                                           "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"])}


def education_level(highest) -> str | float:
    if not isinstance(highest, str) or highest in ("NOT STATED/DK", "NOT APPLICABLE"):
        return np.nan
    h = highest.upper()
    if any(k in h for k in ("UNDERGRADUATE", "MASTERS", "PHD")):
        return "University"
    if any(k in h for k in ("DIPLOMA", "CERTIFICATE", "VOCATIONAL")):
        return "TVET / certificate / diploma"
    if any(k in h for k in ("FORM 4", "FORM 5", "FORM 6", "ADULT SECONDARY")):
        return "Completed secondary (KCSE)"
    if any(k in h for k in ("FORM 1", "FORM 2", "FORM 3")):
        return "Some secondary"
    return "Primary or less"


def employer_type(d24) -> str:
    s = str(d24).upper()
    if any(k in s for k in ("NATIONAL GOVERNMENT", "COUNTY GOVERNMENT", "TSC", "BOM", "SCHOOL BOARD")):
        return "Government (incl. TSC, county, BOM)"
    if "PRIVATE SECTOR" in s:
        return "Formal private company"
    if "JUA KALI" in s or "INFORMAL" in s:
        return "Informal business (jua kali)"
    if "AGRICULTURE" in s:
        return "Small-scale farm"
    if "HOUSEHOLD" in s:
        return "Private household (domestic)"
    return "NGO / faith-based / other"


INDUSTRY_KEYWORDS = [
    ("Agriculture", ("growing", "farming", "crop", "livestock", "animal", "agricult", "fishing", "forestry")),
    ("Education", ("education",)),
    ("Construction", ("construction",)),
    ("Trade", ("retail", "wholesale", "sale of")),
    ("Transport", ("transport", "freight", "postal")),
    ("Domestic work", ("households as employers",)),
    ("Hospitality", ("restaurant", "food service", "accommodation", "beverage serving")),
    ("Security", ("security",)),
    ("Health & social work", ("health", "hospital", "medical", "social work")),
    ("Manufacturing", ("manufacture",)),
    ("Public administration", ("public administration", "defence", "public order")),
]


def industry(isic) -> str:
    s = str(isic).lower()
    for name, keys in INDUSTRY_KEYWORDS:
        if any(k in s for k in keys):
            return name
    return "Other services"


def verify(path=config.RAW_FILE) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Put the KCHS 2022 individuals file at {path} "
                                "(free login: https://statistics.knbs.or.ke/nada/index.php/catalog/131)")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != config.RAW_SHA256:
        print("Warning: file differs from the release this project was built on; results may differ.")


def tenure_months(start_year, start_month, quarter) -> np.ndarray:
    """Months between the start of the job and the middle of the interview quarter (floored at 0)."""
    im = pd.Series(quarter).map(config.QUARTER_MID_MONTH).to_numpy(dtype=float)
    months = (config.SURVEY_YEAR * 12 + im) - (np.asarray(start_year, dtype=float) * 12 + np.asarray(start_month, dtype=float))
    return np.clip(months, 0, None)


def load_employees() -> tuple[pd.DataFrame, dict]:
    import pyreadstat

    verify()
    L, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=LABELLED, apply_value_formats=True)
    R, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=NUMERIC + ["qrt"])
    steps = {"all_individuals": len(L)}

    df = pd.DataFrame({
        config.CLUSTER: L["clid"], "county": L["county"].astype(str), "urban_rural": L["resid"].astype(str),
        "sex": L["b04"].astype(str), "age": pd.to_numeric(R["b05_years"], errors="coerce"),
        "education": L["c08"].map(education_level), "status": L["d13_primary"].astype(str),
        "employer": L["d24"].map(employer_type), "industry": L["d23_isic"].map(industry),
        "firm_size": L["d25"].astype(str), "contract": L["d47_type"].astype(str),
        "tax_deducted": (L["d46"] == "YES").astype(int), "union": (L["d50"] == "YES").astype(int),
        "wants_change": L["d34"].astype(str),
        "benefits": sum((L[f"d45_{i}"] == "Yes").astype(int) for i in range(1, 7)),
        "start_year": pd.to_numeric(R["d26_year"], errors="coerce"),
        "start_month_known": L["d26_months"].isin(list(MONTHS)).astype(int),
        "start_month": L["d26_months"].map(MONTHS).fillna(config.UNKNOWN_START_MONTH),
        "quarter": pd.to_numeric(R["qrt"], errors="coerce").astype("Int64"),
        config.WEIGHT: pd.to_numeric(L["annual_indweight_labour"], errors="coerce"),
    })
    df["region"] = df["county"].map(COUNTY_TO_REGION)

    df = df[df["status"].isin(["PAID EMPLOYEE (OUTSIDE HH )", "PAID EMPLOYEE ( WITHIN HH )"])]
    steps["paid_employees"] = len(df)
    df = df[df["age"].between(*config.WORKING_AGES)]
    steps["aged_15_64"] = len(df)
    df = df[df["start_year"].notna() & df["quarter"].notna() & df[config.WEIGHT].notna()]
    steps["with_start_date_and_weight"] = len(df)
    df = df.assign(tenure_months=tenure_months(df["start_year"], df["start_month"], df["quarter"]))
    # can't have worked for this employer since before age 10
    df = df[df["tenure_months"] / 12 <= df["age"] - 10]
    steps["plausible_tenure"] = len(df)

    df["tenure_years"] = df["tenure_months"] / 12
    df[config.TARGET] = (df["tenure_months"] < config.SHORT_TENURE_MONTHS).astype(int)
    df["education"] = pd.Categorical(df["education"], EDUCATION_ORDER, ordered=True)
    df["contract"] = df["contract"].replace({"nan": "Not stated", "IMPLIED CONTRACT": "VERBAL AGREEMENT"}).str.title()
    df["formality"] = np.where(df["tax_deducted"] == 1, "Formal (PAYE deducted)", "Informal (no PAYE)")
    return df.reset_index(drop=True), steps
