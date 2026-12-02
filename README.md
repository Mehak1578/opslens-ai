# OpsLens AI - Intelligent Technical Incident Management
Supervised ML + LLM triage for IT incidents.

**Tech stack:** Python, pandas, NumPy, scikit-learn, Matplotlib + Seaborn, Streamlit (web framework),
SQLite, LLM API (optional: Groq or Hugging Face).

## What it does
1. Users register / log in and submit an incident (title + description).
2. Text is cleaned (lowercase, symbols/numbers removed, stopwords removed, stemming) and converted with TF-IDF (1-2 grams).
3. Classifiers predict **Category** (Network, Database, Auth, UI) and **Priority** (P1-P4) with confidence.
4. An LLM writes a root-cause summary (rule-based fallback when no API key is set).
5. Incidents are stored in SQLite; admin gets a dashboard.

## Setup (VS Code terminal)
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Trained models and results are already included. If they are missing, the app trains them automatically on first run.

## Optional: real LLM summaries
Copy `.env.example` to `.env`, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` (or `huggingface` + `HF_API_KEY`).
Without a key the summary shows "Source: Rule-based fallback".

## Re-running the ML pipeline manually
```bash
python generate_data.py                # synthetic dataset -> data/incidents.csv
python train.py                        # EDA + 3 models x 2 targets + metrics + confusion matrices
python train.py --data my_file.csv     # use your own dataset (columns: title [optional], description, category, priority)
```

## Files
| File | Purpose |
|---|---|
| generate_data.py | Synthetic historical incident dataset (NumPy/pandas) |
| preprocess.py | Text cleaning shared by training and the app |
| eda.py | Seaborn/Matplotlib EDA plots |
| train.py | TF-IDF, Naive Bayes / Logistic Regression / Random Forest, 5-fold CV, Accuracy, Precision, Recall, F1, Confusion Matrix |
| llm_summary.py | Groq / Hugging Face root-cause summary + fallback |
| db.py | SQLite: users (PBKDF2-hashed passwords) and incidents |
| app.py | Streamlit: Login/Register, Log Incident, My Incidents, Dashboard (admin), Data Insights, Model Performance |
| VIVA_NOTES.md | Concepts and viva Q&A |

## Results (synthetic data, 20% stratified test set)
| Target | Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| Category | Naive Bayes | 0.899 | 0.904 | 0.899 | 0.901 |
| Category | Logistic Regression | 0.883 | 0.887 | 0.884 | 0.884 |
| Category | Random Forest | 0.886 | 0.889 | 0.887 | 0.887 |
| Priority | Naive Bayes | 0.814 | 0.814 | 0.819 | 0.816 |
| Priority | Logistic Regression | 0.927 | 0.932 | 0.928 | 0.930 |
| Priority | Random Forest | 0.921 | 0.925 | 0.923 | 0.924 |

Best models saved: Naive Bayes (category), Logistic Regression (priority; P1 recall 0.97).

## Login / roles
Register is shown first for new visitors. After creating an account, you are signed in automatically; returning users can choose Login.
The first registered account becomes **admin** (all incidents + Dashboard). Other users see only their own incidents.
Your authenticated session is retained during Streamlit reruns; use **Logout** to return to Login.

## Limitations
Synthetic data is cleaner than real tickets; LLM output is a hypothesis, not a verified diagnosis;
keywords cannot capture true business impact; no password reset / email verification.
