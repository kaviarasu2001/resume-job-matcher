# Resume and Job Matcher

Paste a job posting and upload a resume to see which requirements the resume covers, the least covered requirements, and which common skills are missing.

**Live demo:** (https://kaviarasu-resume-job-matcher.streamlit.app/)

## How it works
1. The resume and posting are split into lines.
2. Each line is embedded with `all-MiniLM-L6-v2` (sentence-transformers).
3. For every job line, the closest resume line is found by cosine similarity. A line counts as covered at a score of 0.45 or higher.
4. A keyword check lists known skills that appear in the posting but not in the resume.

Nothing is stored; text is processed in the session only.

## Status and limitations
- This is a prototype. It has **not** been evaluated on a labeled set of real postings.
- A sanity check on three self-written postings (good, medium, and poor fit) ranked them in the expected order: coverage 83%, 50%, and 0%. Those postings were written by me, so this is not evidence of accuracy.
- The 0.45 cutoff and the Strong/Moderate/Weak bands are untuned guesses.
- Embeddings are weaker on short tool-list lines, so the keyword check is used alongside them.
- The skills list is small and fixed.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Tech
Python, sentence-transformers, pypdf, Streamlit
## Demo

**Best case: a posting that matches the resume**
![Best fit result](demo_best_fit.png)

**Worst case: an unrelated sales posting**
![Worst fit result](demo_worst_fit.png)

Both postings were written by me as test examples.
