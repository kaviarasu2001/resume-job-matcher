import re
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Resume and Job Matcher")
st.title("Resume and Job Matcher")
st.caption("Compares a resume with a job posting using sentence embeddings plus a keyword check. "
           "Nothing is stored. Scores are rough guides, not hiring decisions.")

SKILLS = ["python", "sql", "machine learning", "deep learning", "nlp", "pandas", "numpy",
          "scikit-learn", "tensorflow", "pytorch", "docker", "git", "aws", "azure", "gcp",
          "tableau", "power bi", "excel", "statistics", "data visualization", "spark",
          "streamlit", "flask", "fastapi", "rag", "llm", "transformers", "computer vision",
          "time series", "a/b testing", "etl", "java", "c++", "linux", "mlops", "airflow",
          "javascript", "react", "kubernetes", "ci/cd", "matlab", "autocad", "solidworks"]
COVER_T = 0.45


@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def to_lines(text, min_words=4):
    parts = re.split(r"\n+|•|(?<=[.;])\s+", text)
    return [p.strip() for p in parts if len(p.split()) >= min_words]


def has(skill, text):
    pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


resume_file = st.file_uploader("Upload your resume (PDF)", type="pdf")
resume_paste = st.text_area("...or paste your resume text", height=150)
jd = st.text_area("Paste the job posting", height=220)

if st.button("Analyze"):
    if resume_file is not None:
        resume = "\n".join((p.extract_text() or "") for p in PdfReader(resume_file).pages)
    else:
        resume = resume_paste

    r_lines, j_lines = to_lines(resume), to_lines(jd)
    if not r_lines or not j_lines:
        st.warning("Please provide both a resume and a job posting with a few full sentences each.")
    else:
        model = get_model()
        R = model.encode(r_lines, normalize_embeddings=True)
        J = model.encode(j_lines, normalize_embeddings=True)
        best = (J @ R.T).max(axis=1)
        coverage = float((best >= COVER_T).mean())

        c1, c2 = st.columns(2)
        c1.metric("Requirements covered", f"{coverage:.0%}")
        c2.metric("Average match score", f"{float(best.mean()):.2f}")
        if coverage >= 0.7:
            st.success("Strong match")
        elif coverage >= 0.4:
            st.info("Moderate match")
        else:
            st.warning("Weak match")

        st.subheader("Least covered requirements")
        for i in best.argsort()[:5]:
            st.write(f"**{best[i]:.2f}** | {j_lines[i]}")

        needed = [s for s in SKILLS if has(s, jd)]
        missing = [s for s in needed if not has(s, resume)]
        matched = [s for s in needed if has(s, resume)]
        st.subheader("Skills check")
        st.write("In the posting and your resume: " + (", ".join(matched) or "none found"))
        st.write("In the posting but not your resume: " + (", ".join(missing) or "none found"))
        st.caption("Only add a missing skill to your resume if you genuinely have it.")
