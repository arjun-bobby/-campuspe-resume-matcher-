"""predict(resume, job_description) -> JSON-serialisable dict.

How the output is produced
1. PairFeaturizer parses both texts (skills, years, degree, mandatory vs preferred
   requirements) and computes similarity features - same code as training.
2. The trained classifier returns P(Unsuitable), P(Partially Suitable), P(Suitable).
3. score = 100 * (0.5 * P(Partial) + 1.0 * P(Suitable))  -> expected suitability, 0-100.
   label = score bucket using two cut-offs tuned on cross-validation (stored in the
   model file), so label and score never contradict each other.
4. The rule-based parse results are reported back as matched skills, missing
   requirements and experience/qualification assessments, and per-feature model
   contributions (TreeSHAP) give the explanation.

Missing information vs confirmed mismatch
- "not_stated": the resume (or JD) simply does not say (e.g. no dates, no degree).
  The model sees this as NaN, a separate state from "low".
- "confirmed_mismatch": both sides state a value and the resume is below the JD
  (e.g. JD asks 5+ years, resume shows ~2 years).
- Skills absent from the resume are "not_found_in_resume": text cannot prove a
  person lacks a skill, only that the resume does not evidence it.
"""
import os
import re
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .models import expected_score, score_to_label
from .parsing import DEGREE_NAMES

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib")
SCORE_MEANING = ("0-100 expected suitability: 100 x (0.5 x P(Partially Suitable) + 1.0 x P(Suitable)), "
                 "where P(.) are the model's class probabilities. It is a relative fit estimate, not a "
                 "probability of being hired. Label = score bucket with cut-offs tuned on validation data.")

# Plain-English names used in explanations.
FEATURE_TEXT = {
    "emb_cos": "overall semantic similarity of resume and JD",
    "emb_best_chunk": "similarity of the most relevant resume section",
    "tfidf_cos": "keyword overlap (TF-IDF) between resume and JD",
    "n_jd_skills": "number of skills the JD lists",
    "n_mandatory": "number of mandatory skills in the JD",
    "n_preferred": "number of preferred skills in the JD",
    "n_resume_skills": "number of recognised skills in the resume",
    "mand_matched": "count of mandatory skills found in the resume",
    "mand_coverage": "share of mandatory skills found in the resume",
    "pref_coverage": "share of preferred skills found in the resume",
    "tech_coverage": "share of the JD's technical skills found",
    "skill_jaccard": "overall skill-set overlap",
    "resume_years": "candidate's years of experience",
    "jd_years": "years of experience the JD requires",
    "years_gap": "experience surplus/shortfall vs the JD",
    "meets_years": "whether the experience requirement is met",
    "resume_degree": "candidate's education level",
    "jd_degree": "education level the JD requires",
    "degree_gap": "education above/below the JD requirement",
    "domain_cos": "agreement of job family (e.g. finance vs software)",
    "same_domain": "resume and JD in the same job family",
    "log_resume_len": "resume length",
    "log_jd_len": "JD length",
    "emb_pct_resume_pool": "how this resume ranks vs other resumes for this JD (semantic)",
    "emb_pct_jd_pool": "how this JD ranks vs other JDs for this resume (semantic)",
    "tfidf_pct_resume_pool": "how this resume ranks vs other resumes for this JD (keywords)",
    "tfidf_pct_jd_pool": "how this JD ranks vs other JDs for this resume (keywords)",
}


@lru_cache(maxsize=1)
def load_artefact(path: str = None):
    return joblib.load(path or os.environ.get("MATCHER_MODEL_PATH", DEFAULT_MODEL))


def _experience(res, jd):
    req, have = jd["years"], res["years"]
    if req is None and have is None:
        status, text = "not_stated", "Neither the JD nor the resume states years of experience."
    elif req is None:
        status, text = "not_required", f"JD states no experience requirement; resume shows ~{have:.1f} years."
    elif have is None:
        status, text = "not_stated", (f"JD asks for {req}+ years but the resume has no dates or stated "
                                      "experience - missing information, not a confirmed shortfall.")
    elif have >= req:
        status = "meets"
        text = f"Resume shows ~{have:.1f} years vs {req}+ required."
        if have - req > 8:
            text += " Candidate may be over-qualified for this level (strongly linked to 'No Fit' in the training data)."
    else:
        status, text = "confirmed_mismatch", f"Resume shows ~{have:.1f} years, below the {req}+ years required."
    return {"required_years": req, "candidate_years": have, "candidate_years_source": res["years_source"],
            "status": status, "summary": text}


def _qualification(res, jd):
    req, have = jd["degree"], res["degree"]
    rn, hn = DEGREE_NAMES[req], DEGREE_NAMES[have]
    if req is None:
        status, text = "not_required", f"JD names no degree requirement; resume: {hn}."
    elif have is None:
        status, text = "not_stated", f"JD expects {rn}; no degree found in the resume (missing information)."
    elif have >= req:
        status, text = "meets", f"Resume shows {hn}; JD expects {rn}."
    else:
        status, text = "confirmed_mismatch", f"Resume shows {hn}, below the {rn} the JD expects."
    return {"required_degree": rn, "candidate_degree": hn, "status": status, "summary": text}


def _explain(art, X, label, exp, qual, matched, missing_skills, warnings):
    names, contrib = art["explainer"].contributions(X)
    c = contrib[0]
    order = np.argsort(c)
    pos = [FEATURE_TEXT.get(names[i], names[i]) for i in order[::-1][:3] if c[i] > 0.05]
    neg = [FEATURE_TEXT.get(names[i], names[i]) for i in order[:3] if c[i] < -0.05]
    gaps = [s["summary"] for s in (exp, qual) if s["status"] == "not_stated"]
    parts = [f"Predicted '{label}'."]
    if matched:
        parts.append(f"{len(matched)} JD skill(s) evidenced in the resume.")
    if missing_skills:
        parts.append(f"{len(missing_skills)} mandatory skill(s) not found: {', '.join(missing_skills[:6])}.")
    parts.append(exp["summary"])
    parts.append(qual["summary"])
    if pos:
        parts.append("Pushing the score up: " + "; ".join(pos) + ".")
    if neg:
        parts.append("Pushing the score down: " + "; ".join(neg) + ".")
    return {"summary": " ".join(parts), "top_positive_factors": pos, "top_negative_factors": neg,
            "information_gaps": gaps, "warnings": warnings}


# Longest resume in the training data is ~25k characters. Longer inputs are truncated so a
# pathological input (e.g. a 10 MB paste) cannot make one prediction take seconds.
MAX_CHARS = 40_000
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]")
_LETTER = re.compile(r"[^\W\d_]")


def _sanitise(text, name, warnings):
    """Coerce any input to clean text: None -> "", bytes -> utf-8, other types -> str()."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "ignore")
    elif not isinstance(text, str):
        text = str(text)
    text = _CONTROL.sub(" ", text)
    if len(text) > MAX_CHARS:
        warnings.append(f"{name} longer than {MAX_CHARS:,} characters; only the first {MAX_CHARS:,} were used.")
        text = text[:MAX_CHARS]
    letters = _LETTER.findall(text)
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.5:
        warnings.append(f"{name} appears to be mostly non-English; the model was trained on English text only, "
                        "so this prediction is unreliable.")
    return text


def _insufficient_input(art, resume, job_description, warnings):
    """Valid, JSON-serialisable answer when there is nothing to score (no letters in an input).

    This is a rule, not a model prediction: with no evidence in the resume, nothing can be matched.
    """
    which = [n for n, t in (("resume", resume), ("job description", job_description)) if not _LETTER.search(t)]
    note = f"Insufficient input: the {' and the '.join(which)} contain(s) no readable text, so no prediction was made."
    na = {"status": "not_stated", "summary": "Not assessable: input text is empty or unreadable."}
    return {
        "score": 0.0,
        "label": "Unsuitable",
        "probabilities": {n: (1.0 if n == "Unsuitable" else 0.0) for n in art["label_names"]},
        "matched_skills": [],
        "missing_mandatory_requirements": [],
        "missing_preferred_skills": [],
        "experience_assessment": {"required_years": None, "candidate_years": None, "candidate_years_source": None, **na},
        "qualification_assessment": {"required_degree": "not stated", "candidate_degree": "not stated", **na},
        "explanation": {"summary": note, "top_positive_factors": [], "top_negative_factors": [],
                        "information_gaps": [note], "warnings": warnings + [note], "confidence": "low"},
        "input_valid": False,
        "score_meaning": SCORE_MEANING,
        "model": {"family": art["family"], "cv_macro_f1": art["cv_macro_f1"]},
    }


def predict(resume: str, job_description: str) -> dict:
    """Score one resume against one job description. See module docstring for semantics.

    Never raises on odd input: None/non-string/huge/non-English/empty text returns a valid dict
    with explanatory warnings. Deterministic: same input -> same output (no sampling anywhere).
    """
    art = load_artefact()
    warnings = []
    resume = _sanitise(resume, "Resume", warnings)
    job_description = _sanitise(job_description, "Job description", warnings)
    if not _LETTER.search(resume) or not _LETTER.search(job_description):
        return _insufficient_input(art, resume, job_description, warnings)
    if len(resume.split()) < 30:
        warnings.append("Resume is very short (<30 words); prediction is low-confidence.")
    if len(job_description.split()) < 15:
        warnings.append("Job description is very short (<15 words); requirements may be missed.")

    res, jd, feats, inter = art["featurizer"].transform_one(resume, job_description)
    X = pd.DataFrame([feats], columns=art["feature_names"])
    proba = art["model"].predict_proba(X, inter[None, :])
    score = float(expected_score(proba)[0])
    label = art["label_names"][int(score_to_label([score], art["cuts"])[0])]

    if not jd["skills"]:
        warnings.append("No skills from the taxonomy were recognised in the JD; the score relies on text "
                        "similarity only (possible unfamiliar role).")
    if not res["skills"]:
        warnings.append("No skills from the taxonomy were recognised in the resume.")

    matched = sorted(jd["skills"] & res["skills"])
    missing_mand = sorted(jd["mandatory"] - res["skills"])
    exp, qual = _experience(res, jd), _qualification(res, jd)

    missing = [{"requirement": f"skill: {s}", "status": "not_found_in_resume"} for s in missing_mand]
    for name, a in [("experience", exp), ("qualification", qual)]:
        if a["status"] in ("confirmed_mismatch", "not_stated") and (
                (name == "experience" and a["required_years"] is not None) or
                (name == "qualification" and a["required_degree"] != "not stated")):
            missing.append({"requirement": name, "status": a["status"], "detail": a["summary"]})

    top_p = float(proba.max())
    confidence = "high" if top_p >= 0.7 else "medium" if top_p >= 0.5 else "low"
    if warnings:
        confidence = "low"
    explanation = _explain(art, X, label, exp, qual, matched, missing_mand, warnings)
    explanation["confidence"] = confidence

    return {
        "score": round(score, 1),
        "label": label,
        "probabilities": {n: round(float(p), 4) for n, p in zip(art["label_names"], proba[0])},
        "matched_skills": matched,
        "missing_mandatory_requirements": missing,
        "missing_preferred_skills": sorted(jd["preferred"] - res["skills"]),
        "experience_assessment": exp,
        "qualification_assessment": qual,
        "explanation": explanation,
        "input_valid": True,
        "score_meaning": SCORE_MEANING,
        "model": {"family": art["family"], "cv_macro_f1": art["cv_macro_f1"]},
    }
