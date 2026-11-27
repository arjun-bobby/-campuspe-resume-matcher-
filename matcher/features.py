"""Turn a (resume, job description) pair into model features.

Two kinds of output:
* `pair_features(...)`  -> dict of ~25 interpretable numeric features
  (skill coverage, experience gap, degree gap, domain agreement, text similarity).
  NaN means "information not available" - the model pipelines impute it AND
  receive a missing-indicator column, so "unknown" is learned separately from "low".
* `embedding_interaction(...)` -> 768-d vector [u*v, |u-v|] for the MLP model.

Document parsing (`parse_resume`, `parse_jd`) is done once per unique document.
"""
import math

import numpy as np

from . import parsing
from .taxonomy import SKILLS, TECHNICAL_DOMAINS, domain_profile, find_skills, main_domain
from .text import clean_text


def parse_resume(raw: str) -> dict:
    text = clean_text(raw)
    skills = find_skills(text)
    years, years_src = parsing.resume_years_experience(text)
    return {
        "text": text,
        "skills": skills,
        "years": years,
        "years_source": years_src,
        "degree": parsing.resume_degree_level(text),
        "domain": main_domain(skills),
        "domain_profile": domain_profile(skills),
    }


def parse_jd(raw: str) -> dict:
    text = clean_text(raw)
    skills = find_skills(text)
    mand, pref, explicit = parsing.jd_requirements(text)
    return {
        "text": text,
        "skills": skills,
        "mandatory": mand,
        "preferred": pref,
        "n_explicit_mandatory": explicit,
        "years": parsing.jd_required_years(text),
        "degree": parsing.jd_degree_level(text),
        "domain": main_domain(skills),
        "domain_profile": domain_profile(skills),
        "title": parsing.jd_title(text),
    }


def _ratio(num, den):
    return num / den if den else float("nan")


def _cos(a: dict, b: dict):
    va = np.array([a[d] for d in TECHNICAL_DOMAINS], float)
    vb = np.array([b[d] for d in TECHNICAL_DOMAINS], float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    return float(va @ vb / (na * nb)) if na and nb else float("nan")


def _nan(x):
    return float("nan") if x is None else float(x)


FEATURE_NAMES = [
    "emb_cos", "emb_best_chunk", "tfidf_cos",
    "n_jd_skills", "n_mandatory", "n_preferred", "n_resume_skills",
    "mand_matched", "mand_coverage", "pref_coverage", "tech_coverage", "skill_jaccard",
    "resume_years", "jd_years", "years_gap", "meets_years",
    "resume_degree", "jd_degree", "degree_gap",
    "domain_cos", "same_domain", "log_resume_len", "log_jd_len",
    # v2 (added after the first experiment round, see EXPERIMENTS.md): similarity *relative*
    # to a reference pool of training documents. Raw cosine values depend heavily on how
    # generic a JD is; a percentile says "is this resume unusually close for THIS JD?"
    "emb_pct_resume_pool", "emb_pct_jd_pool", "tfidf_pct_resume_pool", "tfidf_pct_jd_pool",
]


def pair_features(res: dict, jd: dict, res_emb, jd_emb, tfidf_cos: float, pool: dict = None) -> dict:
    """Compute FEATURE_NAMES for one pair. res_emb/jd_emb are (mean, chunks) tuples."""
    rs = res["skills"]
    tech_jd = {s for s in jd["skills"] if SKILLS[s][0] != "soft"}
    mand_hit = jd["mandatory"] & rs
    f = {
        "emb_cos": float(res_emb[0] @ jd_emb[0]),
        # best-matching resume chunk vs the JD: rewards one highly relevant job in a long resume
        "emb_best_chunk": float((res_emb[1] @ jd_emb[0]).max()),
        "tfidf_cos": float(tfidf_cos),
        "n_jd_skills": len(jd["skills"]),
        "n_mandatory": len(jd["mandatory"]),
        "n_preferred": len(jd["preferred"]),
        "n_resume_skills": len(rs),
        "mand_matched": len(mand_hit),
        "mand_coverage": _ratio(len(mand_hit), len(jd["mandatory"])),
        "pref_coverage": _ratio(len(jd["preferred"] & rs), len(jd["preferred"])),
        "tech_coverage": _ratio(len(tech_jd & rs), len(tech_jd)),
        "skill_jaccard": _ratio(len(jd["skills"] & rs), len(jd["skills"] | rs)),
        "resume_years": _nan(res["years"]),
        "jd_years": _nan(jd["years"]),
        "years_gap": _nan(None if res["years"] is None or jd["years"] is None else res["years"] - jd["years"]),
        "meets_years": _nan(None if res["years"] is None or jd["years"] is None else res["years"] >= jd["years"]),
        "resume_degree": _nan(res["degree"]),
        "jd_degree": _nan(jd["degree"]),
        "degree_gap": _nan(None if res["degree"] is None or jd["degree"] is None else res["degree"] - jd["degree"]),
        "domain_cos": _cos(res["domain_profile"], jd["domain_profile"]),
        "same_domain": float(res["domain"] == jd["domain"] and jd["domain"] != "unknown"),
        "log_resume_len": math.log1p(len(res["text"])),
        "log_jd_len": math.log1p(len(jd["text"])),
    }
    pool = pool or {}
    for k in ["emb_pct_resume_pool", "emb_pct_jd_pool", "tfidf_pct_resume_pool", "tfidf_pct_jd_pool"]:
        f[k] = pool.get(k, float("nan"))
    return f


def embedding_interaction(res_emb, jd_emb):
    u, v = res_emb[0], jd_emb[0]
    return np.concatenate([u * v, np.abs(u - v)])
