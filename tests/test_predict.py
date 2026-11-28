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


ODD_INPUTS = {
    "empty": ("", ""),
    "whitespace": ("  \n\t ", JD),
    "garbage": ("asdkj qwe 12312 !!@@ ####", "zzzz xxx"),
    "numbers_only": ("2019 - 2025 " * 200, JD),
    "hindi": ("मैं एक डेटा विश्लेषक हूँ। SQL और Excel में 3 साल का अनुभव।", JD),
    "chinese": ("数据分析师，五年经验", "招聘数据分析师"),
    "emoji_unicode": ("🚀 Data analyst ✅ SQL, Excel — 2019 – Present \ufeff", JD),
    "control_chars": ("\x00\x01 SQL Excel \x7f", JD),
    "huge_resume": (GOOD * 2000, JD),           # ~1 MB of text
    "no_sections": ("python sql excel tableau power bi dashboards reports " * 5, JD),
    "non_string": (12345, ["not", "a", "string"]),
    "bytes": (GOOD.encode("utf-8"), JD.encode("utf-8")),
}


def test_odd_inputs_never_crash():
    for name, (r, j) in ODD_INPUTS.items():
        out = predict(r, j)
        assert KEYS <= set(out), name
        assert 0 <= out["score"] <= 100, name
        assert out["label"] in {"Suitable", "Partially Suitable", "Unsuitable"}, name
        json.dumps(out)


def test_insufficient_input_is_flagged():
    for r, j in [("", JD), (GOOD, "   "), ("12345 !!!", JD), (None, None)]:
        out = predict(r, j)
        assert out["input_valid"] is False and out["score"] == 0.0
        assert any("Insufficient input" in w for w in out["explanation"]["warnings"])


def test_warnings_for_huge_and_non_english():
    assert any("only the first" in w for w in predict(GOOD * 2000, JD)["explanation"]["warnings"])
    assert any("non-English" in w for w in predict(ODD_INPUTS["hindi"][0], JD)["explanation"]["warnings"])


def test_deterministic():
    """Same input -> identical output, also when other predictions run in between."""
    first = json.dumps(predict(GOOD, JD), sort_keys=True)
    predict(BAD, JD)
    for _ in range(3):
        assert json.dumps(predict(GOOD, JD), sort_keys=True) == first
