"""OpsLens AI - Streamlit portal with Login/Registration.   Run:  streamlit run app.py"""
import os
import joblib
import pandas as pd
import streamlit as st

from db import authenticate, load_incidents, register_user, save_incident
from llm_summary import generate_summary
from preprocess import clean_text

st.set_page_config(page_title="OpsLens AI", page_icon="🛠️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2rem;}
.hero {text-align:center; padding: 1rem 0 0.5rem 0;}
.hero h1 {margin-bottom: 0;}
.hero p {color: #6b7280;}
</style>""", unsafe_allow_html=True)

MODEL_FILES = ["models/category_model.joblib", "models/priority_model.joblib"]


def ensure_models():
    """If models/data are missing (fresh clone), create them automatically."""
    if all(os.path.exists(p) for p in MODEL_FILES):
        return
    with st.spinner("First run: generating data and training models (about a minute)..."):
        import generate_data
        import train
        if not os.path.exists("data/incidents.csv"):
            generate_data.generate()
        train.main()


@st.cache_resource
def load_models():
    ensure_models()
    return joblib.load(MODEL_FILES[0]), joblib.load(MODEL_FILES[1])


# ---------------------------------------------------------------- auth page
def auth_page():
    st.markdown('<div class="hero"><h1>🛠️ OpsLens AI</h1>'
                '<p>Intelligent technical incident management</p></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        default_tab = "🔐 Login" if st.session_state.get("auth_login_first") else "🆕 Register"
        register_tab, login_tab = st.tabs(["🆕 Register", "🔐 Login"], default=default_tab)
        with register_tab:
            with st.form("register_form"):
                name = st.text_input("Name")
                email = st.text_input("Email")
                pw1 = st.text_input("Password", type="password")
                pw2 = st.text_input("Confirm Password", type="password")
                register = st.form_submit_button("Create account")
            if register:
                ok, msg = register_user(name, email, pw1, pw2)
                if ok:
                    user = authenticate(name, pw1)
                    if user:
                        st.session_state["user"] = user
                        st.session_state.pop("auth_login_first", None)
                        st.rerun()
                    st.session_state["auth_login_first"] = True
                    st.error("Account created, but automatic sign-in failed. Please log in.")
                else:
                    st.error(msg)
        with login_tab:
            with st.form("login_form"):
                ident = st.text_input("Username or email")
                pw = st.text_input("Password", type="password")
                go = st.form_submit_button("Login")
            if go:
                user = authenticate(ident, pw)
                if user:
                    st.session_state["user"] = user
                    st.session_state.pop("auth_login_first", None)
                    st.rerun()
                else:
                    st.error("Invalid username/email or password.")


# ---------------------------------------------------------------- tabs
def log_incident_tab(user, cat_model, pri_model):
    with st.form("incident_form"):
        title = st.text_input("Incident title", placeholder="e.g. Login page throws 500 error")
        description = st.text_area("Description", height=150,
                                   placeholder="What happened, who is affected, since when...")
        submitted = st.form_submit_button("Submit & Analyse")
    if not submitted:
        return
    if not title.strip() or not description.strip():
        st.warning("Please enter both a title and a description.")
        return
    text = clean_text(title + " " + description)
    cat_p = pd.Series(cat_model.predict_proba([text])[0], index=cat_model.classes_)
    pri_p = pd.Series(pri_model.predict_proba([text])[0], index=pri_model.classes_)
    category, priority = cat_p.idxmax(), pri_p.idxmax()
    with st.spinner("Generating root-cause summary..."):
        summary, source = generate_summary(title, description, category, priority)
    save_incident(user_id=user["id"], reporter=user["username"], title=title, description=description,
                  category=category, category_conf=float(cat_p.max()), priority=priority,
                  priority_conf=float(pri_p.max()), summary=summary, summary_source=source)
    if priority == "P1":
        st.error("🚨 P1 CRITICAL incident - escalate to the on-call team immediately.")
    c1, c2 = st.columns(2)
    c1.metric("Predicted Category", category, f"{cat_p.max():.0%} confidence", delta_color="off")
    c2.metric("Predicted Priority", priority, f"{pri_p.max():.0%} confidence", delta_color="off")
    b1, b2 = st.columns(2)
    b1.caption("Category probabilities"); b1.bar_chart(cat_p)
    b2.caption("Priority probabilities"); b2.bar_chart(pri_p)
    st.subheader("Root-cause summary")
    st.info(summary)
    st.caption(f"Source: {source}. AI-generated hypothesis, not a verified diagnosis.")


def my_incidents_tab(user):
    mine = load_incidents(user["id"])
    if mine.empty:
        st.write("You have not logged any incidents yet.")
        return
    f1, f2 = st.columns(2)
    cats = f1.multiselect("Filter category", sorted(mine.category.unique()))
    pris = f2.multiselect("Filter priority", sorted(mine.priority.unique()))
    if cats: mine = mine[mine.category.isin(cats)]
    if pris: mine = mine[mine.priority.isin(pris)]
    st.dataframe(mine[["id", "created_at", "title", "category", "priority", "summary"]])
    st.download_button("Download CSV", mine.to_csv(index=False), "my_incidents.csv", "text/csv")


def dashboard_tab():
    df = load_incidents()
    if df.empty:
        st.write("No incidents logged yet.")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total incidents", len(df))
    k2.metric("P1 incidents", int((df.priority == "P1").sum()))
    k3.metric("Most common category", df.category.mode()[0])
    k4.metric("Users reporting", df.user_id.nunique())
    a, b = st.columns(2)
    a.subheader("By category"); a.bar_chart(df.category.value_counts())
    b.subheader("By priority"); b.bar_chart(df.priority.value_counts().sort_index())
    st.subheader("Category vs priority")
    st.dataframe(pd.crosstab(df.category, df.priority))
    st.subheader("All incidents (all users)")
    st.dataframe(df[["id", "created_at", "reporter", "title", "category", "priority", "summary"]])
    st.download_button("Download all as CSV", df.to_csv(index=False), "all_incidents.csv", "text/csv")


def insights_tab():
    st.caption("Exploratory data analysis of the historical incident dataset used for training.")
    shown = False
    for f, cap in [("eda_class_distribution", "Class distribution"), ("eda_category_vs_priority", "Category vs priority"),
                   ("eda_text_length", "Ticket length"), ("eda_top_words", "Most frequent words per category")]:
        if os.path.exists(f"results/{f}.png"):
            st.subheader(cap); st.image(f"results/{f}.png", width=650); shown = True
    if not shown:
        st.write("Run `python train.py` to generate the plots.")


def performance_tab():
    path = "results/model_comparison.csv"
    if not os.path.exists(path):
        st.write("Run `python train.py` first.")
        return
    res = pd.read_csv(path)
    st.subheader("Model comparison (test set + 5-fold cross-validation)")
    st.dataframe(res)
    if os.path.exists("results/model_comparison.png"):
        st.image("results/model_comparison.png", width=900)
    st.subheader("Confusion matrix and classification report")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target", ["category", "priority"])
    model = c2.selectbox("Model", ["Naive Bayes", "Logistic Regression", "Random Forest"])
    tag = f"{target}_{model.replace(' ', '_').lower()}"
    left, right = st.columns(2)
    if os.path.exists(f"results/cm_{tag}.png"):
        left.image(f"results/cm_{tag}.png", width=450)
    if os.path.exists(f"results/report_{tag}.txt"):
        right.code(open(f"results/report_{tag}.txt").read())


# ---------------------------------------------------------------- main app
def main_app(user):
    cat_model, pri_model = load_models()
    is_admin = user["role"] == "admin"
    with st.sidebar:
        st.markdown(f"### 👤 {user['username']}")
        st.caption(f"{user['email']}  \nRole: **{user['role']}**")
        if st.button("Logout"):
            st.session_state.pop("user", None)
            st.session_state["auth_login_first"] = True
            st.rerun()
    st.title("🛠️ OpsLens AI")
    names = (["📝 Log Incident", "📋 My Incidents"] + (["📊 Dashboard"] if is_admin else [])
             + ["🔍 Data Insights", "🎯 Model Performance"])
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["📝 Log Incident"]: log_incident_tab(user, cat_model, pri_model)
    with tabs["📋 My Incidents"]: my_incidents_tab(user)
    if is_admin:
        with tabs["📊 Dashboard"]: dashboard_tab()
    with tabs["🔍 Data Insights"]: insights_tab()
    with tabs["🎯 Model Performance"]: performance_tab()


if "user" in st.session_state:
    main_app(st.session_state["user"])
else:
    auth_page()
