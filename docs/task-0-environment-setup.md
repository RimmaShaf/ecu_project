# Task 0: Environment Bootstrapping

**Branch:** `feat/environment-setup`  
**Goal:** Configure the workspace using `uv` for a fully isolated, reproducible development environment.

---

## Why This Matters

Modern Python projects live and die by their dependency management. `uv` (by Astral) is a Rust-backed package manager that replaces `pip` and `venv` with dramatically faster resolution and installation. Setting this up correctly from day one prevents "works on my machine" bugs and models industry-standard practices for 2nd-year students.

---

## Deliverables

- [ ] `.venv/` directory created via `uv`
- [ ] `requirements.txt` file listing all project dependencies
- [ ] Project runs cleanly from a fresh clone with a single setup sequence

---

## Setup Sequence

```bash
# 1. Create the virtual environment
uv venv .venv

# 2. Activate it
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install all dependencies
uv pip install -r requirements.txt
```

---

## `requirements.txt` Contents

```
streamlit
pandas
numpy
scikit-learn
joblib
plotly
playwright
pytest
```

> After adding `playwright`, run `playwright install chromium` to download the browser binary needed for Task 5.

---

## File Structure to Scaffold

Create the following empty files and directories so the repository shape is established before any code is written:

```
wooroloo-app/
├── data/
│   └── (place WF_Data_V3.csv here)
├── models/               ← created empty; .gitkeep recommended
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py  ← empty stub
│   └── ml_engine.py      ← empty stub
├── docs/                 ← this folder
├── app.py                ← empty stub
├── visual_agent_test.py  ← empty stub
└── requirements.txt
```

---

## Acceptance Criteria

- Running `python -c "import streamlit, sklearn, joblib, plotly, playwright"` inside the `.venv` produces no errors.
- The `.venv/` directory is listed in `.gitignore` and is **not** committed.
- All stub files exist at the correct paths.

---

## Commit Message

```
feat(env): bootstrap uv virtual environment and project scaffold
```
