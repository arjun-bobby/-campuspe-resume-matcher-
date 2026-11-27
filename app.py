"""Basic Streamlit UI.  Run:  streamlit run app.py

Resume: upload a PDF/TXT or paste text. JD: paste text. Shows every predict() output.
"""
import io
import json

import streamlit as st
from pypdf import PdfReader

from matcher import predict

st.set_page_config(page_title="CampusPe resume-JD matcher", layout="wide")
st.title("Resume - Job Description Suitability")
st.caption("ML model (LightGBM on engineered + embedding features). Runs fully locally, no paid APIs.")


def pdf_to_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


left, right = st.columns(2)
with left:
    st.subheader("Resume")
    upload = st.file_uploader("Upload resume (PDF or .txt)", type=["pdf", "txt"])
    resume_text = st.text_area("...or paste resume text", height=300)
    if upload is not None:
        raw = upload.read()
        resume_text = pdf_to_text(raw) if upload.name.lower().endswith(".pdf") else raw.decode("utf-8", "ignore")
        if not resume_text.strip():
            st.warning("No text could be extracted from this PDF (scanned image?). Paste the text instead.")
        with st.expander("Extracted resume text"):
            st.text(resume_text[:5000])
with right:
    st.subheader("Job description")
    jd_text = st.text_area("Paste the job description", height=380)

if st.button("Evaluate", type="primary", disabled=not (resume_text.strip() and jd_text.strip())):
    with st.spinner("Scoring..."):
        out = predict(resume_text, jd_text)
    c1, c2, c3 = st.columns(3)
    c1.metric("Match score (0-100)", out["score"])
    c2.metric("Suitability", out["label"])
    c3.metric("Confidence", out["explanation"]["confidence"])
    st.info(out["explanation"]["summary"])
    for w in out["explanation"]["warnings"]:
        st.warning(w)

    a, b = st.columns(2)
    with a:
        st.markdown("**Matched skills**")
        st.write(", ".join(out["matched_skills"]) or "none recognised")
        st.markdown("**Missing mandatory requirements**")
        if out["missing_mandatory_requirements"]:
            st.table([{"requirement": m["requirement"], "status": m["status"]}
                      for m in out["missing_mandatory_requirements"]])
        else:
            st.write("none")
        st.markdown("**Missing preferred skills**")
        st.write(", ".join(out["missing_preferred_skills"]) or "none")
    with b:
        st.markdown("**Experience assessment**")
        st.write(f"`{out['experience_assessment']['status']}` - {out['experience_assessment']['summary']}")
        st.markdown("**Qualification assessment**")
        st.write(f"`{out['qualification_assessment']['status']}` - {out['qualification_assessment']['summary']}")
        st.markdown("**Class probabilities**")
        st.bar_chart(out["probabilities"])
    st.caption("Status legend: `not_stated` = information missing from the text (unknown), "
               "`confirmed_mismatch` = stated and below the requirement, `not_found_in_resume` = skill not evidenced.")
    st.caption(out["score_meaning"])
    with st.expander("Raw JSON output"):
        st.code(json.dumps(out, indent=2), language="json")
