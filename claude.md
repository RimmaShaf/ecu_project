# Project Context & Rules

## Tech Stack & Core Tools
- **Language:** Python 3.10+ (Strict type hints required)
- **Frontend Framework:** Streamlit
- **Machine Learning:** Scikit-Learn (RandomForestRegressor), Pandas, NumPy
- **Data Source:** ECU Dataset 140 (Wooroloo Bushfire Severity)
- **Serialization:** Joblib (for saving/loading models)
- **Visualization:** Plotly Express

---
##Workflow 

- add -done to the task file when you're done

## Environment, Dependency, & Initialization Rules
- **Tooling:** Use `uv` exclusively for virtual environment management and package installation. Do not use standard `pip` or `python -m venv`.
- **Automatic Isolation:** Before running any commands, check for the existence of a local virtual environment (`.venv`).
- **Setup Trigger:** If a virtual environment does not exist, automatically run the setup sequence using `uv`:
  ```bash
  uv venv .venv
  source .venv/bin/activate  
  uv pip install -r requirements.txt
  ```
  
Execution Constraint: Always ensure the .venv is activated for all subsequent terminal execution tasks (running data pipelines, model training, or launching the Streamlit app).


## AI Behavior & Code Style
- **Architecture over Spaghetti:** Always adhere to a modular architecture. Do not bundle data processing, model training, and the Streamlit UI into a single monolithic file.
- **Conciseness:** Be highly concise. Do not explain basic Python or elementary data science concepts unless explicitly asked.
- **Verification:** Always check existing source files (`src/data_pipeline.py`, `src/ml_engine.py`) before generating code to prevent duplication.
- **Type Safety:** Use strict type hints / static typing across all data processing and ML functions.

---

## Data & Machine Learning Constraints
- **Data Ingestion:** Always cache heavy data loading operations using Streamlit’s `@st.cache_data` or `@st.cache_resource` to optimize app performance.
- **No In-App Training:** Never train the machine learning model inside the `app.py` runtime. The model must be trained via `src/ml_engine.py` and saved to the `models/` directory as a `.joblib` file. `app.py` must only load the pre-trained weights for inference.
- **Feature Order:** Ensure that the feature array passed to `model.predict()` precisely matches the order, shape, and scaling of the features used during model training.

---

## Git & Micro-Commit Workflow
- **Branch Strategy:** Never commit directly to the `main` branch. Create modular branches using kebab-case:
  - `feat/data-pipeline`
  - `feat/ml-engine`
  - `feat/streamlit-ui`
- **Micro-commits:** Stage and commit changes after completing distinct sub-tasks (e.g., finishing the data loading function, saving the model weights, adding the sidebar).
- **Commit Messages:** Follow the **Conventional Commits** specification. Examples:
  * `feat(data): implement clean data ingestion pipeline`
  * `feat(ml): train random forest and export joblib model`
  * `feat(ui): add interactive map visualization to streamlit`


## Educational/Pedagogical Guardrails
- **Readability First:** Write clean, legible code. Favor explicit, standard loops and clear variables over highly advanced, implicit Python shorthand (e.g., deep list comprehensions or complex lambda functions) unless requested.
- **Explainable Code:** When generating code, include brief, highly instructional comments explaining *why* a particular step is occurring (e.g., explaining why we perform a train-test split).