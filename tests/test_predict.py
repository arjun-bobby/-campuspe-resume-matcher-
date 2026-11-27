"""Smoke tests for the public API.  Run:  python -m pytest -q tests/"""
import json

from matcher import predict

JD = """Data Analyst
Requirements:
- 2+ years of experience in data analysis
- Strong SQL and Excel skills
- Experience with Power BI or Tableau dashboards
- Bachelor's degree required
Preferred: Python is a plus."""

GOOD = """Priya Nair
Summary
Data analyst with 4 years of experience building SQL reports and Power BI dashboards.
Skills
SQL, Excel, Power BI, Tableau, Python, statistics
Experience
Data Analyst, Infosys 06/2021 - 05/2025
Education
Bachelor's degree in Statistics, Pune University"""

BAD = """Rohan Gupta
Summary
Registered nurse with 6 years of patient care experience in ICU settings.
Skills
Patient care, nursing, medical records, phlebotomy
Experience
Staff Nurse, Apollo Hospitals 01/2019 - 12/2024
Education
Bachelor's degree in Nursing"""

KEYS = {"score", "label", "matched_skills", "missing_mandatory_requirements", "experience_assessment",
        "qualification_assessment", "explanation"}


def test_output_contract():
    out = predict(GOOD, JD)
    assert KEYS <= set(out)
    assert 0 <= out["score"] <= 100
    assert out["label"] in {"Suitable", "Partially Suitable", "Unsuitable"}
    json.dumps(out)  # must be JSON-serialisable


def test_ranking_sane():
    assert predict(GOOD, JD)["score"] > predict(BAD, JD)["score"]
    assert "sql" in predict(GOOD, JD)["matched_skills"]


def test_missing_vs_mismatch():
    no_dates = "Data analyst. Skills: SQL, Excel, Power BI. Built dashboards for several teams at a retail company."
    out = predict(no_dates, JD)
    assert out["experience_assessment"]["status"] == "not_stated"
    junior = GOOD.replace("4 years", "1 year").replace("06/2021 - 05/2025", "06/2024 - 05/2025")
    assert predict(junior, JD)["experience_assessment"]["status"] == "confirmed_mismatch"


def test_degenerate_inputs():
    for r, j in [("", ""), ("hello", JD), (GOOD, "x"), (None, None)]:
        out = predict(r, j)
        assert out["label"] in {"Suitable", "Partially Suitable", "Unsuitable"}
        json.dumps(out)
