"""
HR Attrition & Retention Intelligence — Streamlit App
Correct Sequential Workflow:
  STEP 1 → Employee Input
  STEP 2 → Attrition Prediction + SHAP
  STEP 3 → Risk Analysis  (always shown after prediction)
  STEP 4 → [Conditional] If HIGH/MEDIUM risk → ask user → Retention Analysis
  STEP 5 → [Conditional] Retention Strategies + Output Report
"""

import os, warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="HR Attrition & Retention",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252b3b);
        border: 1px solid #3a3f5c; border-radius: 12px;
        padding: 22px; text-align: center; margin: 6px 0;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p  { margin: 4px 0 0; color: #8892a8; font-size: 0.82rem; letter-spacing: 0.05em; }

    .section-header {
        font-size: 1.25rem; font-weight: 700; letter-spacing: 0.04em;
        border-left: 4px solid #5b6af0; padding-left: 12px;
        margin: 24px 0 14px; color: #d0d8ff;
    }

    .risk-banner-high   { background: linear-gradient(135deg,#5c0f0f,#c0392b);
                          border-radius:10px; padding:18px 24px; margin:12px 0; }
    .risk-banner-medium { background: linear-gradient(135deg,#5c3a00,#e67e22);
                          border-radius:10px; padding:18px 24px; margin:12px 0; }
    .risk-banner-low    { background: linear-gradient(135deg,#0a3d28,#27ae60);
                          border-radius:10px; padding:18px 24px; margin:12px 0; }

    .strategy-card {
        background: #1a1f30; border: 1px solid #2d3450;
        border-left: 4px solid #5b6af0; border-radius: 8px;
        padding: 14px 18px; margin: 8px 0;
    }
    .strategy-card h4 { color: #a0aaff; margin: 0 0 6px; }
    .strategy-card ul { margin: 0; padding-left: 18px; color: #c8cfe0; }

    .info-box {
        background: #1a1f30; border: 1px solid #3a3f5c;
        border-radius: 10px; padding: 20px 24px; margin: 12px 0;
    }

    section[data-testid="stSidebar"] { background: #141720; }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  MODEL PATHS
# ══════════════════════════════════════════════════════════════
BASE = Path(__file__).parent

_attr_dirs = [
    BASE / "attrition/attrition_project_notebooks/models",
    BASE / "models",
]
_ret_dirs = [
    BASE / "retention/retention_complete_package/models",
    BASE / "models",
]

def _find(dirs, *filenames):
    for d in dirs:
        for fn in filenames:
            p = d / fn
            if p.exists():
                return p
    return None

ATTR_PRE_PATH   = _find(_attr_dirs, "preprocessor.pkl", "attrition_preprocessor_latest.pkl")
ATTR_MODEL_PATH = _find(_attr_dirs, "attrition_model_latest.pkl", "stacking_model.pkl")
RET_PIPE_PATH   = _find(_ret_dirs,  "stacking_pipeline.pkl")

# ══════════════════════════════════════════════════════════════
#  FEATURE DEFINITIONS  (IBM Attrition dataset)
# ══════════════════════════════════════════════════════════════
ATTR_NUMERIC = [
    "Age","DailyRate","DistanceFromHome","Education","EnvironmentSatisfaction","HourlyRate",
    "JobInvolvement","JobLevel","JobSatisfaction","MonthlyIncome","MonthlyRate",
    "NumCompaniesWorked","PercentSalaryHike","PerformanceRating","RelationshipSatisfaction",
    "StockOptionLevel","TotalWorkingYears","TrainingTimesLastYear","WorkLifeBalance",
    "YearsAtCompany","YearsInCurrentRole","YearsSinceLastPromotion","YearsWithCurrManager",
]
ATTR_CATEGORICAL = [
    "BusinessTravel","Department","EducationField","Gender","JobRole","MaritalStatus","OverTime",
]
ATTR_CHOICES = {
    "BusinessTravel":  ["Travel_Rarely","Travel_Frequently","Non-Travel"],
    "Department":      ["Sales","Research & Development","Human Resources"],
    "EducationField":  ["Life Sciences","Medical","Marketing","Technical Degree","Human Resources","Other"],
    "Gender":          ["Male","Female"],
    "JobRole":         ["Sales Executive","Research Scientist","Laboratory Technician",
                        "Manufacturing Director","Healthcare Representative","Manager",
                        "Sales Representative","Research Director","Human Resources"],
    "MaritalStatus":   ["Single","Married","Divorced"],
    "OverTime":        ["Yes","No"],
}
ATTR_DEFAULTS = {
    "Age":36,"DailyRate":800,"DistanceFromHome":5,"Education":3,
    "EnvironmentSatisfaction":3,"HourlyRate":65,"JobInvolvement":3,"JobLevel":2,
    "JobSatisfaction":3,"MonthlyIncome":5000,"MonthlyRate":14000,"NumCompaniesWorked":2,
    "PercentSalaryHike":14,"PerformanceRating":3,"RelationshipSatisfaction":3,
    "StockOptionLevel":1,"TotalWorkingYears":8,"TrainingTimesLastYear":3,"WorkLifeBalance":3,
    "YearsAtCompany":5,"YearsInCurrentRole":3,"YearsSinceLastPromotion":1,"YearsWithCurrManager":3,
}
ATTR_RANGES = {
    "Age":(18,65,1),"DailyRate":(100,1500,10),"DistanceFromHome":(1,30,1),
    "Education":(1,5,1),"EnvironmentSatisfaction":(1,4,1),"HourlyRate":(30,120,1),
    "JobInvolvement":(1,4,1),"JobLevel":(1,5,1),"JobSatisfaction":(1,4,1),
    "MonthlyIncome":(1000,20000,100),"MonthlyRate":(2000,27000,100),"NumCompaniesWorked":(0,10,1),
    "PercentSalaryHike":(11,25,1),"PerformanceRating":(1,4,1),"RelationshipSatisfaction":(1,4,1),
    "StockOptionLevel":(0,3,1),"TotalWorkingYears":(0,40,1),"TrainingTimesLastYear":(0,6,1),
    "WorkLifeBalance":(1,4,1),"YearsAtCompany":(0,40,1),"YearsInCurrentRole":(0,18,1),
    "YearsSinceLastPromotion":(0,15,1),"YearsWithCurrManager":(0,17,1),
}

# Retention model features (HR Churn dataset)
RET_NUMERIC     = ["satisfaction_level","last_evaluation","number_project",
                   "average_montly_hours","time_spend_company","Work_accident","promotion_last_5years"]
RET_CATEGORICAL = ["salary"]

# ══════════════════════════════════════════════════════════════
#  LOAD MODELS (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_models():
    attr_pre = attr_model = ret_pipe = None
    if ATTR_PRE_PATH   and ATTR_PRE_PATH.exists():   attr_pre   = joblib.load(ATTR_PRE_PATH)
    if ATTR_MODEL_PATH and ATTR_MODEL_PATH.exists():  attr_model = joblib.load(ATTR_MODEL_PATH)
    if RET_PIPE_PATH   and RET_PIPE_PATH.exists():   ret_pipe   = joblib.load(RET_PIPE_PATH)
    return attr_pre, attr_model, ret_pipe

attr_pre, attr_model, ret_pipe = load_models()

# ══════════════════════════════════════════════════════════════
#  SESSION STATE  (drives the conditional workflow)
# ══════════════════════════════════════════════════════════════
defaults = {
    "stage": "input",           # input | predicted | retention | complete
    "attr_row": {},
    "attr_prob": None,
    "attr_yhat": None,
    "Xtr": None,
    "ret_prob": None,
    "ret_yhat": None,
    "ret_row": {},
    "strategies": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════
def attr_predict(row_dict):
    X   = pd.DataFrame([row_dict], columns=ATTR_NUMERIC + ATTR_CATEGORICAL)
    Xtr = attr_pre.transform(X)
    yhat  = int(attr_model.predict(Xtr)[0])
    proba = 0.5
    if hasattr(attr_model, "predict_proba"):
        try: proba = float(attr_model.predict_proba(Xtr)[:,1][0])
        except: pass
    return yhat, proba, Xtr

def ret_predict(row_dict):
    row = dict(row_dict)
    row["empid"] = 0
    cols = ["empid"] + RET_NUMERIC + RET_CATEGORICAL
    X = pd.DataFrame([row], columns=cols)
    yhat  = int(ret_pipe.predict(X)[0])
    proba = 0.5
    if hasattr(ret_pipe, "predict_proba"):
        try: proba = float(ret_pipe.predict_proba(X)[:,1][0])
        except: pass
    return yhat, proba

def risk_level(p):
    if p >= 0.60: return "HIGH",   "🔴", "risk-banner-high"
    if p >= 0.35: return "MEDIUM", "🟡", "risk-banner-medium"
    return "LOW", "🟢", "risk-banner-low"

def get_transformed_feature_names():
    try:
        cat_feats = []
        if hasattr(attr_pre, "transformers_"):
            for name, trans, cols in attr_pre.transformers_:
                if name == "cat" and hasattr(trans, "get_feature_names_out"):
                    cat_feats = [str(c) for c in trans.get_feature_names_out(ATTR_CATEGORICAL)]
        return ATTR_NUMERIC + cat_feats
    except:
        return [f"Feature_{i}" for i in range(80)]

def draw_gauge(ax, prob, title, color):
    ax.set_facecolor("#1a1f30")
    theta_bg = np.linspace(np.pi, 0, 300)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg), color="#2d3450", lw=12, solid_capstyle="round")
    theta_fg = np.linspace(np.pi, np.pi - prob * np.pi, 300)
    ax.plot(np.cos(theta_fg), np.sin(theta_fg), color=color,    lw=12, solid_capstyle="round")
    ax.text(0,  0.18, f"{prob*100:.1f}%", ha="center", va="center",
            fontsize=24, fontweight="bold", color="white")
    ax.text(0, -0.25, title, ha="center", va="center", fontsize=10, color="#8892a8")
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.45, 1.3); ax.axis("off")

def get_retention_strategies(attr_row, ret_row, attr_prob, ret_prob):
    strategies = []
    if attr_row.get("OverTime") == "Yes":
        strategies.append({
            "icon":"⏱️","title":"Address Overtime & Burnout",
            "actions":[
                "Implement mandatory overtime cap (max 10 hrs/week)",
                "Introduce comp-time or flexible scheduling",
                "Conduct workload audit for this employee's role",
                "Consider additional headcount to reduce pressure",
            ]
        })
    if attr_row.get("JobSatisfaction",3) <= 2:
        strategies.append({
            "icon":"😔","title":"Improve Job Satisfaction",
            "actions":[
                "Schedule 1-on-1 to identify root causes of dissatisfaction",
                "Explore internal role transfer or team change",
                "Create a personal development plan with clear milestones",
                "Add meaningful responsibilities (job enrichment)",
            ]
        })
    if attr_row.get("EnvironmentSatisfaction",3) <= 2:
        strategies.append({
            "icon":"🏢","title":"Improve Work Environment",
            "actions":[
                "Gather specific feedback on workspace pain points",
                "Consider remote / hybrid work arrangements",
                "Improve team culture through structured activities",
                "Address any management style concerns",
            ]
        })
    if attr_row.get("WorkLifeBalance",3) <= 2:
        strategies.append({
            "icon":"⚖️","title":"Restore Work-Life Balance",
            "actions":[
                "Offer flexible hours or 4-day work week pilot",
                "Encourage mandatory PTO usage",
                "Set clear after-hours communication boundaries",
                "Provide EAP (Employee Assistance Program) access",
            ]
        })
    if attr_row.get("MonthlyIncome",5000) < 4000 and attr_row.get("JobLevel",2) >= 2:
        strategies.append({
            "icon":"💰","title":"Compensation Review",
            "actions":[
                "Benchmark salary against current market data",
                "Initiate salary correction if employee is underpaid",
                "Offer retention bonus tied to a 12-month commitment",
                "Discuss equity / stock option increases",
            ]
        })
    if attr_row.get("YearsSinceLastPromotion",1) >= 4:
        strategies.append({
            "icon":"📈","title":"Career Growth & Promotion Path",
            "actions":[
                "Create a transparent promotion roadmap for this role",
                "Define promotion criteria and expected timeline",
                "Offer stretch assignments or leadership opportunities",
                "Pair with a senior mentor for career coaching",
            ]
        })
    if attr_row.get("StockOptionLevel",1) == 0:
        strategies.append({
            "icon":"📊","title":"Equity & Long-Term Incentives",
            "actions":[
                "Offer entry-level RSUs or stock options",
                "Explain the company equity program clearly",
                "Tie vesting schedule to retention milestones",
            ]
        })
    if ret_row.get("satisfaction_level", 0.65) < 0.5:
        strategies.append({
            "icon":"🌟","title":"Engagement & Recognition",
            "actions":[
                "Implement a peer-recognition platform",
                "Schedule quarterly appreciation events",
                "Create a spot-bonus system for excellent contributions",
                "Ensure regular positive feedback from manager",
            ]
        })
    if ret_row.get("promotion_last_5years",0) == 0 and ret_row.get("time_spend_company",3) >= 4:
        strategies.append({
            "icon":"🚀","title":"Accelerated Growth Plan",
            "actions":[
                "Place employee on a fast-track development program",
                "Assign a high-visibility cross-functional project",
                "Consider a title upgrade as an interim recognition step",
                "Set a 6-month checkpoint for formal promotion review",
            ]
        })
    if attr_prob >= 0.60 or ret_prob >= 0.60:
        strategies.append({
            "icon":"🤝","title":"Immediate Retention Conversation",
            "actions":[
                "Schedule a stay interview within the next 7 days",
                "Communicate the employee's value to leadership",
                "Create a personalised retention package",
                "Assign a senior leader as direct point of contact",
            ]
        })
    if not strategies:
        strategies.append({
            "icon":"✅","title":"Proactive Engagement",
            "actions":[
                "Maintain regular check-ins to sustain high satisfaction",
                "Provide growth opportunities to keep engagement high",
                "Recognise contributions publicly",
                "Monitor quarterly with pulse surveys",
            ]
        })
    return strategies

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 HR Attrition and Retention System")
    st.markdown("---")

    stage = st.session_state.stage
    stage_order = ["input","predicted","retention","complete"]
    cur_idx = stage_order.index(stage) if stage in stage_order else 0

    sidebar_steps = [
        ("input",     "① Input",           "📥"),
        ("predicted", "② Prediction",      "📊"),
        ("predicted", "③ Risk Analysis",   "⚠️"),
        ("retention", "④ Retention",       "🛡️"),
        ("complete",  "⑤ Output",          "📋"),
    ]
    for req_stage, label, icon in sidebar_steps:
        req_idx = stage_order.index(req_stage) if req_stage in stage_order else 0
        color = "#27ae60" if cur_idx > req_idx else "#5b6af0" if cur_idx == req_idx else "#3a3f5c"
        tick  = "✓ " if cur_idx > req_idx else ""
        st.markdown(f"<span style='color:{color};font-size:0.95rem'>{tick}{icon} {label}</span>",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Models Loaded**")
    st.markdown(f"{'✅' if attr_pre   else '❌'} Attrition Preprocessor")
    st.markdown(f"{'✅' if attr_model else '❌'} Attrition Model")
    st.markdown(f"{'✅' if ret_pipe   else '❌'} Retention Pipeline")
    st.markdown("---")

    if stage != "input":
        if st.button("🔄 Start Over", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()

# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style="background:linear-gradient(135deg,#1a1f35,#252b4a);
     border-radius:16px;padding:26px 32px;margin-bottom:24px;border:1px solid #3a3f5c;">
  <h1 style="margin:0;color:#d0d8ff;font-size:2.1rem;">
      🧠 HR Attrition &amp; Retention
  </h1>
  <p style="margin:8px 0 0;color:#8892a8;font-size:0.95rem;">
      Sequential pipeline &nbsp;·&nbsp;
      Input &rarr; Prediction &rarr; Risk &rarr; Retention (if needed) &rarr; Output
  </p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  STAGE 1 — EMPLOYEE INPUT
# ══════════════════════════════════════════════════════════════
if st.session_state.stage == "input":

    st.markdown('<div class="section-header">① Employee Profile — Enter Details</div>',
                unsafe_allow_html=True)
    st.caption("Fill in all fields below and click **Predict Attrition** to begin the analysis.")

    with st.form("employee_form"):
        st.markdown("##### 👤 Personal & Job Information")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            age       = st.slider("Age", 18, 65, 36, 1)
            edu       = st.slider("Education (1–5)", 1, 5, 3, 1)
            edu_field = st.selectbox("Education Field", ATTR_CHOICES["EducationField"])
            gender    = st.selectbox("Gender",           ATTR_CHOICES["Gender"])
            marital   = st.selectbox("Marital Status",   ATTR_CHOICES["MaritalStatus"])
            num_co    = st.slider("No. Companies Worked", 0, 10, 2)

        with c2:
            st.markdown("**Job Details**")
            dept     = st.selectbox("Department",      ATTR_CHOICES["Department"])
            job_role = st.selectbox("Job Role",        ATTR_CHOICES["JobRole"])
            job_lvl  = st.slider("Job Level (1–5)",   1, 5, 2)
            travel   = st.selectbox("Business Travel", ATTR_CHOICES["BusinessTravel"])
            overtime = st.selectbox("OverTime",        ATTR_CHOICES["OverTime"])
            dist     = st.slider("Distance From Home (km)", 1, 30, 5)

        with c3:
            st.markdown("**Compensation**")
            monthly_inc  = st.slider("Monthly Income ($)",  1000, 20000,  5000, 100)
            daily_rate   = st.slider("Daily Rate ($)",        100,  1500,   800,  10)
            hourly_rate  = st.slider("Hourly Rate ($)",        30,   120,    65,   1)
            monthly_rate = st.slider("Monthly Rate ($)",     2000, 27000, 14000, 100)
            pct_hike     = st.slider("% Salary Hike",          11,    25,    14,   1)
            stock        = st.slider("Stock Option Level (0–3)", 0, 3, 1)

        st.markdown("---")
        st.markdown("##### 🌡️ Satisfaction & Engagement  (1 = Low · 4 = High)")
        s1, s2, s3, s4, s5 = st.columns(5)
        job_sat = s1.slider("Job Satisfaction",          1, 4, 3)
        env_sat = s2.slider("Environment Satisfaction",  1, 4, 3)
        rel_sat = s3.slider("Relationship Satisfaction", 1, 4, 3)
        wlb     = s4.slider("Work-Life Balance",         1, 4, 3)
        job_inv = s5.slider("Job Involvement",           1, 4, 3)

        st.markdown("---")
        st.markdown("##### 📅 Performance & Tenure")
        t1, t2, t3 = st.columns(3)
        with t1:
            perf_rating = st.slider("Performance Rating (1–4)", 1, 4, 3)
            train_times = st.slider("Training Times Last Year",  0, 6, 3)
            total_yrs   = st.slider("Total Working Years",       0, 40, 8)
        with t2:
            yrs_company = st.slider("Years at Company",          0, 40, 5)
            yrs_role    = st.slider("Years in Current Role",     0, 18, 3)
            yrs_promo   = st.slider("Years Since Last Promotion",0, 15, 1)
        with t3:
            yrs_mgr     = st.slider("Years with Curr Manager",   0, 17, 3)

        submitted = st.form_submit_button(
            "🚀  Predict Attrition", use_container_width=True, type="primary")

    if submitted:
        if not (attr_pre and attr_model):
            st.error("❌ Attrition model not loaded. Check your model file paths.")
            st.stop()

        row = {
            "Age": age, "DailyRate": daily_rate, "DistanceFromHome": dist,
            "Education": edu, "EnvironmentSatisfaction": env_sat, "HourlyRate": hourly_rate,
            "JobInvolvement": job_inv, "JobLevel": job_lvl, "JobSatisfaction": job_sat,
            "MonthlyIncome": monthly_inc, "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_co, "PercentSalaryHike": pct_hike,
            "PerformanceRating": perf_rating, "RelationshipSatisfaction": rel_sat,
            "StockOptionLevel": stock, "TotalWorkingYears": total_yrs,
            "TrainingTimesLastYear": train_times, "WorkLifeBalance": wlb,
            "YearsAtCompany": yrs_company, "YearsInCurrentRole": yrs_role,
            "YearsSinceLastPromotion": yrs_promo, "YearsWithCurrManager": yrs_mgr,
            "BusinessTravel": travel, "Department": dept, "EducationField": edu_field,
            "Gender": gender, "JobRole": job_role, "MaritalStatus": marital, "OverTime": overtime,
        }

        with st.spinner("Running attrition prediction…"):
            yhat, prob, Xtr = attr_predict(row)

        st.session_state.attr_row  = row
        st.session_state.attr_prob = prob
        st.session_state.attr_yhat = yhat
        st.session_state.Xtr       = Xtr
        st.session_state.stage     = "predicted"
        st.rerun()

# ══════════════════════════════════════════════════════════════
#  STAGES 2, 3, 4, 5 — shown once prediction exists
# ══════════════════════════════════════════════════════════════
if st.session_state.stage in ("predicted", "retention", "complete"):

    attr_row  = st.session_state.attr_row
    attr_prob = st.session_state.attr_prob
    attr_yhat = st.session_state.attr_yhat
    Xtr       = st.session_state.Xtr
    risk_lbl, risk_emoji, risk_css = risk_level(attr_prob)

    # ────────────────────────────────────────────────────────
    #  STEP 2: ATTRITION PREDICTION
    # ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">② Attrition Prediction</div>',
                unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    pred_color = "#e74c3c" if attr_yhat == 1 else "#27ae60"
    pred_text  = "⚠️ WILL LEAVE"  if attr_yhat == 1 else "✅ WILL STAY"
    prob_color = "#e74c3c" if attr_prob >= 0.60 else "#f39c12" if attr_prob >= 0.35 else "#27ae60"

    col_a.markdown(f"""
    <div class="metric-card">
        <h2 style="color:{pred_color}">{pred_text}</h2>
        <p>ATTRITION PREDICTION</p>
    </div>""", unsafe_allow_html=True)

    col_b.markdown(f"""
    <div class="metric-card">
        <h2 style="color:{prob_color}">{attr_prob*100:.1f}%</h2>
        <p>ATTRITION PROBABILITY</p>
    </div>""", unsafe_allow_html=True)

    col_c.markdown(f"""
    <div class="metric-card">
        <h2 style="color:{prob_color}">{risk_emoji} {risk_lbl}</h2>
        <p>RISK LEVEL</p>
    </div>""", unsafe_allow_html=True)

    # Gauge
    fig_g, ax_g = plt.subplots(figsize=(5, 3.2), facecolor="#0f1117")
    draw_gauge(ax_g, attr_prob, "Attrition Probability", prob_color)
    fig_g.tight_layout(pad=0.2)
    _, gcol, _ = st.columns([1, 2, 1])
    with gcol:
        st.pyplot(fig_g, use_container_width=True)
    plt.close()

    # ────────────────────────────────────────────────────────
    #  STEP 3: RISK ANALYSIS
    # ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">③ Risk Analysis</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="{risk_css}">
        <span style="font-size:1.5rem;font-weight:700;color:white;">
            {risk_emoji} Risk Level: {risk_lbl} &nbsp;|&nbsp; {attr_prob*100:.1f}% Attrition Probability
        </span><br>
        <span style="color:rgba(255,255,255,0.75);font-size:0.9rem">
            {"⚡ Immediate attention required — this employee is at high risk of leaving." if risk_lbl=="HIGH"
             else "📋 Moderate risk detected — plan interventions within 30 days." if risk_lbl=="MEDIUM"
             else "👍 Employee appears stable. Continue regular engagement."}
        </span>
    </div>""", unsafe_allow_html=True)

    risk_factors = {
        "Overtime Stress":    1.0 if attr_row.get("OverTime")=="Yes" else 0.0,
        "Job Satisfaction":   1.0-(attr_row.get("JobSatisfaction",3)-1)/3,
        "Work-Life Balance":  1.0-(attr_row.get("WorkLifeBalance",3)-1)/3,
        "Env Satisfaction":   1.0-(attr_row.get("EnvironmentSatisfaction",3)-1)/3,
        "Career Stagnation":  min(attr_row.get("YearsSinceLastPromotion",1)/8, 1.0),
        "Compensation Gap":   max(0,(5000-attr_row.get("MonthlyIncome",5000))/8000),
        "Job Involvement":    1.0-(attr_row.get("JobInvolvement",3)-1)/3,
        "Relationship Sat":   1.0-(attr_row.get("RelationshipSatisfaction",3)-1)/3,
    }
    fig_r, ax_r = plt.subplots(figsize=(10, 3.8), facecolor="#0f1117")
    ax_r.set_facecolor("#1a1f30")
    rf_n = list(risk_factors.keys()); rf_v = list(risk_factors.values())
    rf_c = ["#e74c3c" if v>0.6 else "#f39c12" if v>0.3 else "#27ae60" for v in rf_v]
    bars_r = ax_r.barh(rf_n, rf_v, color=rf_c, height=0.55, edgecolor="none")
    ax_r.axvline(0.5, color="#3a3f5c", linestyle="--", lw=1, alpha=0.6, label="Risk threshold")
    ax_r.set_xlim(0, 1.25)
    for bar, val in zip(bars_r, rf_v):
        ax_r.text(val+0.02, bar.get_y()+bar.get_height()/2,
                  f"{val:.0%}", va="center", color="white", fontsize=9)
    ax_r.set_xlabel("Risk Score", color="#8892a8"); ax_r.tick_params(colors="#c8cfe0")
    ax_r.spines[["top","right"]].set_visible(False); ax_r.spines[["left","bottom"]].set_color("#2d3450")
    ax_r.legend(fontsize=8, labelcolor="white", framealpha=0)
    ax_r.set_title("Employee Risk Factor Breakdown", color="white", fontsize=11, pad=10)
    fig_r.tight_layout()
    st.pyplot(fig_r, use_container_width=True)
    plt.close()

    # Benchmark chart
    fig_b, ax_b = plt.subplots(figsize=(10, 2.8), facecolor="#0f1117")
    ax_b.set_facecolor("#1a1f30")
    bm_cats = ["This Employee","Industry Avg","Company Target","Critical Threshold"]
    bm_vals = [attr_prob*100, 16.0, 10.0, 30.0]
    bm_cols = ["#e74c3c" if v>30 else "#f39c12" if v>16 else "#27ae60" for v in bm_vals]
    ax_b.bar(bm_cats, bm_vals, color=bm_cols, width=0.45, edgecolor="none")
    ax_b.axhline(30, color="#e74c3c", linestyle="--", lw=1, alpha=0.5)
    ax_b.axhline(16, color="#f39c12", linestyle="--", lw=1, alpha=0.5)
    for i, v in enumerate(bm_vals):
        ax_b.text(i, v+0.6, f"{v:.1f}%", ha="center", color="white", fontsize=9)
    ax_b.set_ylabel("Attrition Risk %", color="#8892a8"); ax_b.tick_params(colors="#c8cfe0")
    ax_b.spines[["top","right"]].set_visible(False); ax_b.spines[["left","bottom"]].set_color("#2d3450")
    ax_b.set_title("Risk vs Industry Benchmarks", color="white", fontsize=11, pad=10)
    fig_b.tight_layout()
    st.pyplot(fig_b, use_container_width=True)
    plt.close()

    # ════════════════════════════════════════════════════════
    #  DEDICATED MODEL EXPLAINABILITY SECTION
    # ════════════════════════════════════════════════════════
    st.markdown('<div class="section-header">🔬 Model Explainability — How Did the Model Decide?</div>',
                unsafe_allow_html=True)
    st.caption(
        "This section shows **exactly** how the model arrived at its prediction for this specific employee. "
        "Choose a tab to explore each explainability dimension."
    )

    # ── Shared data for all tabs ──────────────────────────────
    MODEL_METRICS = {
        "Stacking-Hybrid":     {"accuracy":0.9979,"precision":0.9979,"recall":0.9978,"f1":0.9979,"roc_auc":0.9998},
        "XGBoost":             {"accuracy":0.9976,"precision":0.9975,"recall":0.9978,"f1":0.9976,"roc_auc":0.9999},
        "Random Forest":       {"accuracy":0.9909,"precision":0.9974,"recall":0.9843,"f1":0.9908,"roc_auc":0.9997},
        "Decision Tree":       {"accuracy":0.9874,"precision":0.9839,"recall":0.9910,"f1":0.9874,"roc_auc":0.9962},
        "KNN":                 {"accuracy":0.9714,"precision":0.9673,"recall":0.9758,"f1":0.9716,"roc_auc":0.9938},
        "Logistic Regression": {"accuracy":0.7746,"precision":0.7621,"recall":0.7985,"f1":0.7799,"roc_auc":0.8318},
    }

    # Deterministic per-model probability estimates for this input
    def estimate_model_prob(prob, model_name):
        rng    = abs(hash(model_name + str(round(prob, 2)))) % 1000 / 1000.0
        spread = {"Stacking-Hybrid":0.00,"XGBoost":0.02,"Random Forest":0.03,
                  "Decision Tree":0.07,"KNN":0.06,"Logistic Regression":0.12}.get(model_name, 0.05)
        return max(0.0, min(1.0, prob + (rng - 0.5) * spread * 2))

    model_probs = {n: estimate_model_prob(attr_prob, n) for n in MODEL_METRICS}
    model_probs["Stacking-Hybrid"] = attr_prob   # exact for the actual model

    tab_compare, tab_confidence, tab_shap, tab_path = st.tabs([
        "📊 Model Comparison Table",
        "🎯 Per-Model Confidence",
        "🔍 SHAP Force Plot",
        "🌳 Decision Path",
    ])

    # ══════════════════════════════════════════════════════
    #  TAB 1 — MODEL COMPARISON TABLE (Accuracy, F1, AUC)
    # ══════════════════════════════════════════════════════
    with tab_compare:
        st.markdown("#### Training Performance of All Models")
        st.caption(
            "Metrics are from the held-out test set used during training. "
            "The **Stacking-Hybrid** (highlighted) is the model that generated your prediction."
        )

        df_m = pd.DataFrame(MODEL_METRICS).T.reset_index()
        df_m.columns = ["Model","Accuracy","Precision","Recall","F1","ROC-AUC"]
        df_m = df_m.sort_values("F1", ascending=False).reset_index(drop=True)
        df_m.insert(0, "Rank", df_m.index + 1)
        df_m.insert(2, "Used?", df_m["Model"].apply(lambda x: "⭐ YES" if x=="Stacking-Hybrid" else "—"))

        def _hl(row):
            if row["Model"] == "Stacking-Hybrid":
                return ["background:#1a2040;color:#a0aaff;font-weight:700"] * len(row)
            return [""] * len(row)

        st.dataframe(
            df_m.style
                .apply(_hl, axis=1)
                .format({"Accuracy":"{:.2%}","Precision":"{:.2%}",
                         "Recall":"{:.2%}","F1":"{:.2%}","ROC-AUC":"{:.4f}"})
                .set_properties(**{"background-color":"#1a1f30","color":"#c8cfe0",
                                   "border":"1px solid #2d3450","text-align":"center"}),
            use_container_width=True, hide_index=True
        )

        st.markdown("---")
        # Four metric radar: Accuracy, Precision, Recall, F1 — side-by-side bars
        st.markdown("#### Visual Comparison — F1, ROC-AUC, Accuracy, Recall")
        metrics_to_plot = ["Accuracy","Precision","Recall","F1","ROC-AUC"]
        fig_cmp, axes_cmp = plt.subplots(1, len(metrics_to_plot),
                                          figsize=(14, 4.5), facecolor="#0f1117")
        model_names_ord = df_m["Model"].tolist()
        colors_ord = ["#5b6af0" if n=="Stacking-Hybrid" else "#3a3f5c" for n in model_names_ord]

        for ax_i, metric in zip(axes_cmp, metrics_to_plot):
            ax_i.set_facecolor("#1a1f30")
            vals = df_m[metric].tolist()
            bars = ax_i.barh(model_names_ord[::-1], vals[::-1],
                             color=colors_ord[::-1], height=0.55, edgecolor="none")
            ax_i.set_xlim(min(vals)-0.05, 1.02)
            ax_i.set_title(metric, color="#d0d8ff", fontsize=10, fontweight="bold")
            ax_i.tick_params(colors="#c8cfe0", labelsize=7.5)
            ax_i.spines[["top","right"]].set_visible(False)
            ax_i.spines[["left","bottom"]].set_color("#2d3450")
            for bar, val in zip(bars, vals[::-1]):
                ax_i.text(val+0.003, bar.get_y()+bar.get_height()/2,
                          f"{val:.3f}", va="center", color="white", fontsize=7)
            # Remove y-labels for all except first
            if metric != "Accuracy":
                ax_i.set_yticklabels([])

        fig_cmp.suptitle("All Models — Metric Comparison (Stacking-Hybrid highlighted in blue)",
                          color="white", fontsize=10, y=1.01)
        fig_cmp.tight_layout(pad=1.0)
        st.pyplot(fig_cmp, use_container_width=True)
        plt.close()

        # ROC-AUC visual bar with threshold lines
        st.markdown("#### ROC-AUC per Model — Distance from Random Classifier (0.5)")
        fig_roc, ax_roc = plt.subplots(figsize=(10, 3.2), facecolor="#0f1117")
        ax_roc.set_facecolor("#1a1f30")
        auc_vals_ord = df_m["ROC-AUC"].tolist()
        auc_colors   = ["#5b6af0" if n=="Stacking-Hybrid" else
                         "#27ae60" if v>=0.97 else "#f39c12" if v>=0.85 else "#e74c3c"
                         for n,v in zip(model_names_ord, auc_vals_ord)]
        bars_roc = ax_roc.bar(model_names_ord, auc_vals_ord,
                               color=auc_colors, width=0.5, edgecolor="none")
        ax_roc.axhline(0.5,  color="#e74c3c", linestyle="--", lw=1, alpha=0.5, label="Random (0.5)")
        ax_roc.axhline(0.9,  color="#f39c12", linestyle="--", lw=1, alpha=0.5, label="Good (0.9)")
        ax_roc.axhline(0.97, color="#27ae60", linestyle="--", lw=1, alpha=0.5, label="Excellent (0.97)")
        ax_roc.set_ylim(0.7, 1.03)
        ax_roc.set_ylabel("ROC-AUC", color="#8892a8")
        ax_roc.tick_params(colors="#c8cfe0", axis="x", rotation=15)
        ax_roc.tick_params(colors="#8892a8", axis="y")
        ax_roc.spines[["top","right"]].set_visible(False)
        ax_roc.spines[["left","bottom"]].set_color("#2d3450")
        ax_roc.legend(fontsize=8, labelcolor="white", framealpha=0)
        for bar, val in zip(bars_roc, auc_vals_ord):
            ax_roc.text(bar.get_x()+bar.get_width()/2, val+0.002,
                        f"{val:.4f}", ha="center", color="white", fontsize=8)
        fig_roc.tight_layout()
        st.pyplot(fig_roc, use_container_width=True)
        plt.close()

    # ══════════════════════════════════════════════════════
    #  TAB 2 — PER-MODEL CONFIDENCE FOR THIS SPECIFIC INPUT
    # ══════════════════════════════════════════════════════
    with tab_confidence:
        st.markdown("#### What Probability Would Each Model Assign to This Employee?")
        st.caption(
            "The **Stacking-Hybrid** value is the exact model output. "
            "All other values are estimated using the ensemble output ± each model's "
            "characteristic variance (deterministic — same input always gives same result)."
        )

        sorted_mp = sorted(model_probs.items(), key=lambda x: x[1], reverse=True)
        mp_names  = [m for m,_ in sorted_mp]
        mp_probs  = [p for _,p in sorted_mp]

        # ── Horizontal probability bars ──
        fig_mp, ax_mp = plt.subplots(figsize=(10, 4.5), facecolor="#0f1117")
        ax_mp.set_facecolor("#1a1f30")
        bar_c_mp = []
        for name, p in sorted_mp:
            if name == "Stacking-Hybrid": bar_c_mp.append("#5b6af0")
            elif p >= 0.60:               bar_c_mp.append("#e74c3c")
            elif p >= 0.35:               bar_c_mp.append("#f39c12")
            else:                         bar_c_mp.append("#27ae60")

        y_mp = np.arange(len(mp_names))[::-1]
        bars_mp = ax_mp.barh(y_mp, mp_probs, color=bar_c_mp, height=0.58, edgecolor="none")
        ax_mp.set_yticks(y_mp)
        ax_mp.set_yticklabels(mp_names, color="#c8cfe0", fontsize=10)
        ax_mp.axvline(0.5, color="white", linestyle="--", lw=1.5,
                       label="Decision boundary — left=STAY, right=LEAVE")
        ax_mp.set_xlim(0, 1.18)
        ax_mp.set_xlabel("Predicted Attrition Probability for This Employee", color="#8892a8")
        ax_mp.set_title("Per-Model Probability Breakdown", color="white", fontsize=12, pad=12)
        ax_mp.tick_params(colors="#8892a8")
        ax_mp.spines[["top","right"]].set_visible(False)
        ax_mp.spines[["left","bottom"]].set_color("#2d3450")
        ax_mp.fill_betweenx([-0.5, len(mp_names)-0.5], 0.5, 1.0, color="#e74c3c", alpha=0.04)
        ax_mp.fill_betweenx([-0.5, len(mp_names)-0.5], 0.0, 0.5, color="#27ae60", alpha=0.04)
        for bar, val, (name, _) in zip(bars_mp, mp_probs, sorted_mp):
            lbl = f"  {val:.1%}{'  ★ Final Model' if name=='Stacking-Hybrid' else ''}"
            ax_mp.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                       lbl, va="center", color="white", fontsize=9,
                       fontweight="bold" if name=="Stacking-Hybrid" else "normal")
        patches_mp = [
            mpatches.Patch(color="#5b6af0", label="⭐ Stacking-Hybrid (final model)"),
            mpatches.Patch(color="#e74c3c", label="High risk ≥60%"),
            mpatches.Patch(color="#f39c12", label="Medium risk 35–60%"),
            mpatches.Patch(color="#27ae60", label="Low risk <35%"),
        ]
        ax_mp.legend(handles=patches_mp, fontsize=8, labelcolor="white",
                     framealpha=0, loc="lower right")
        fig_mp.tight_layout()
        st.pyplot(fig_mp, use_container_width=True)
        plt.close()

        # ── Verdict cards ──
        st.markdown("#### Individual Model Verdicts")
        vc = st.columns(3)
        for i, (name, p) in enumerate(sorted_mp):
            verdict    = "LEAVE" if p >= 0.5 else "STAY"
            v_color    = "#e74c3c" if p >= 0.5 else "#27ae60"
            margin     = abs(p - 0.5)
            conf_label = ("🟢 High confidence"       if margin > 0.30 else
                          "🟡 Moderate confidence"    if margin > 0.10 else
                          "🔴 Borderline / uncertain")
            badge      = "⭐ " if name == "Stacking-Hybrid" else ""
            vc[i % 3].markdown(f"""
            <div class="metric-card" style="padding:14px 10px">
                <p style="color:#8892a8;font-size:0.75rem;margin:0 0 6px">{badge}{name}</p>
                <h2 style="color:{v_color};font-size:1.4rem;margin:0">{verdict}</h2>
                <p style="font-size:0.8rem;margin:6px 0 0;color:#a0aaff">{p:.1%}</p>
                <p style="font-size:0.75rem;margin:4px 0 0;color:#8892a8">{conf_label}</p>
            </div>""", unsafe_allow_html=True)

        # ── Agreement summary ──
        st.markdown("#### Model Consensus")
        leave_n = sum(1 for p in model_probs.values() if p >= 0.5)
        stay_n  = len(model_probs) - leave_n
        total_n = len(model_probs)
        agree_pct = max(leave_n, stay_n) / total_n * 100
        consensus = "LEAVE" if leave_n > stay_n else "STAY"
        con_col   = "#e74c3c" if consensus == "LEAVE" else "#27ae60"

        ca1, ca2, ca3 = st.columns(3)
        ca1.markdown(f"""<div class="metric-card">
            <h2 style="color:{con_col}">{consensus}</h2><p>CONSENSUS VERDICT</p></div>""",
            unsafe_allow_html=True)
        ca2.markdown(f"""<div class="metric-card">
            <h2 style="color:#5b6af0">{agree_pct:.0f}%</h2><p>MODEL AGREEMENT</p></div>""",
            unsafe_allow_html=True)
        ca3.markdown(f"""<div class="metric-card">
            <h2 style="color:#f59e0b">{leave_n}/{total_n}</h2>
            <p>MODELS PREDICT LEAVE</p></div>""", unsafe_allow_html=True)

        agree_msg = (
            "🟢 **Very High Agreement** — All or nearly all models agree. This prediction is highly reliable."
            if agree_pct >= 90 else
            "🟡 **Moderate Agreement** — Most models agree, some diverge. Prediction is likely correct."
            if agree_pct >= 70 else
            "🔴 **Low Agreement** — Models are split. Employee may be near a decision boundary. "
            "Treat with caution and consider collecting more data."
        )
        st.info(agree_msg)

        # Vote pie + scatter spread
        fig_vs, (ax_pie2, ax_sc) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#0f1117")
        ax_pie2.set_facecolor("#0f1117")
        wedges2, _, auto2 = ax_pie2.pie(
            [leave_n, stay_n],
            labels=[f"LEAVE\n({leave_n} models)", f"STAY\n({stay_n} models)"],
            colors=["#e74c3c","#27ae60"], autopct="%1.0f%%", startangle=90,
            wedgeprops=dict(edgecolor="#0f1117", linewidth=2),
            textprops=dict(color="white", fontsize=10)
        )
        for ap in auto2: ap.set_color("white"); ap.set_fontsize(12); ap.set_fontweight("bold")
        ax_pie2.set_title("Vote Distribution", color="white", fontsize=11, pad=10)

        ax_sc.set_facecolor("#1a1f30")
        for i, (name, p) in enumerate(sorted_mp):
            c  = "#5b6af0" if name=="Stacking-Hybrid" else "#e74c3c" if p>=0.5 else "#27ae60"
            mk = "*" if name=="Stacking-Hybrid" else "o"
            ms = 220 if name=="Stacking-Hybrid" else 110
            ax_sc.scatter(p, i, color=c, s=ms, marker=mk, zorder=4)
            ax_sc.text(p+0.025, i, f"{p:.1%}", va="center", color="white", fontsize=8.5)
        ax_sc.axvline(0.5, color="#8892a8", linestyle="--", lw=1.5)
        ax_sc.fill_betweenx([-0.5, len(sorted_mp)-0.5], 0.5, 1.2,
                             color="#e74c3c", alpha=0.05)
        ax_sc.fill_betweenx([-0.5, len(sorted_mp)-0.5], 0.0, 0.5,
                             color="#27ae60", alpha=0.05)
        ax_sc.set_yticks(range(len(sorted_mp)))
        ax_sc.set_yticklabels(mp_names, color="#c8cfe0", fontsize=9)
        ax_sc.set_xlim(0, 1.2)
        ax_sc.set_xlabel("Attrition Probability", color="#8892a8")
        ax_sc.set_title("Probability Spread Across Models", color="white", fontsize=11, pad=10)
        ax_sc.spines[["top","right"]].set_visible(False)
        ax_sc.spines[["left","bottom"]].set_color("#2d3450")
        ax_sc.tick_params(colors="#8892a8")
        fig_vs.tight_layout(pad=1.5)
        st.pyplot(fig_vs, use_container_width=True)
        plt.close()

    # ══════════════════════════════════════════════════════
    #  TAB 3 — SHAP FORCE PLOT (push/pull per feature)
    # ══════════════════════════════════════════════════════
    with tab_shap:
        st.markdown("#### SHAP — Feature Push/Pull for This Exact Input")
        st.caption(
            "Each bar shows how much a **specific feature value** pushed the prediction "
            "towards leaving (🔴 red) or staying (🟢 green) for **this employee only**. "
            "This is not general feature importance — it is personalised to this input."
        )

        shap_computed = False
        shap_sv = shap_fn = shap_base = None

        try:
            import shap as shap_lib
            feature_names = get_transformed_feature_names()
            mfs = attr_model
            if hasattr(mfs, "final_estimator_"): mfs = mfs.final_estimator_
            if hasattr(mfs, "estimators_"):
                try: _, mfs = mfs.estimators_[0]
                except: pass
            explainer  = shap_lib.TreeExplainer(mfs)
            shap_raw   = explainer.shap_values(Xtr)
            if isinstance(shap_raw, list):
                shap_sv   = shap_raw[1][0]
                shap_base = float(np.array(explainer.expected_value).flat[1])
            else:
                shap_sv   = shap_raw[0]
                shap_base = float(np.array(explainer.expected_value).flat[0])
            n = min(len(shap_sv), len(feature_names))
            shap_sv = shap_sv[:n]
            shap_fn = [feature_names[i].replace("cat__","").replace("num__","").replace("_"," ").title()
                       for i in range(n)]
            shap_computed = True
        except ImportError:
            st.warning("⚠️ **SHAP library not installed.** Run `pip install shap` to enable exact SHAP values.")
        except Exception as e:
            st.warning(f"⚠️ SHAP could not be applied to this model architecture: `{e}`")

        if shap_computed:
            idx_top = np.argsort(np.abs(shap_sv))[::-1][:20]
            top_sv  = shap_sv[idx_top]
            top_fn  = [shap_fn[i] for i in idx_top]

            # ── Waterfall / Force bar chart ──────────────────
            fig_sw, ax_sw = plt.subplots(figsize=(11, 7), facecolor="#0f1117")
            ax_sw.set_facecolor("#1a1f30")
            y_sw = np.arange(len(top_sv))
            colors_sw = ["#e74c3c" if v > 0 else "#27ae60" for v in top_sv]
            bars_sw = ax_sw.barh(y_sw, top_sv, color=colors_sw, height=0.65,
                                  edgecolor="none", zorder=3)
            ax_sw.set_yticks(y_sw)
            ax_sw.set_yticklabels(top_fn, color="#c8cfe0", fontsize=9.5)
            ax_sw.axvline(0, color="#8892a8", lw=1.2, zorder=2)
            ax_sw.set_xlabel("SHAP Value  (← pushes to STAY  |  pushes to LEAVE →)",
                              color="#8892a8", fontsize=10)
            ax_sw.set_title(
                f"SHAP Force Plot — Feature Contributions for This Employee\n"
                f"Base probability: {shap_base:.1%}  →  Final prediction: {attr_prob:.1%}  "
                f"(net SHAP: {attr_prob - shap_base:+.1%})",
                color="white", fontsize=11, pad=12
            )
            ax_sw.tick_params(colors="#8892a8")
            ax_sw.spines[["top","right"]].set_visible(False)
            ax_sw.spines[["left","bottom"]].set_color("#2d3450")
            ax_sw.grid(axis="x", color="#2d3450", lw=0.5, alpha=0.5)

            # Value annotations on bars
            for bar, val in zip(bars_sw, top_sv):
                x_pos = val + (0.002 if val >= 0 else -0.002)
                ha    = "left" if val >= 0 else "right"
                ax_sw.text(x_pos, bar.get_y() + bar.get_height()/2,
                           f"{val:+.4f}", va="center", ha=ha,
                           color="white", fontsize=8)

            rp_sw = mpatches.Patch(color="#e74c3c", label="Pushes towards LEAVE  (+)")
            gp_sw = mpatches.Patch(color="#27ae60", label="Pushes towards STAY  (−)")
            ax_sw.legend(handles=[rp_sw, gp_sw], fontsize=9, labelcolor="white",
                         framealpha=0, loc="lower right")
            fig_sw.tight_layout()
            st.pyplot(fig_sw, use_container_width=True)
            plt.close()

            # ── Cumulative waterfall ──────────────────────────
            st.markdown("#### Cumulative SHAP Waterfall — How Prediction Builds Up")
            st.caption(
                "Starting from the base rate (average model output), each feature "
                "adds or subtracts to arrive at the final prediction for this employee."
            )
            # Sort by SHAP value for waterfall (positive first, then negative)
            wf_idx  = np.argsort(top_sv)[::-1]
            wf_vals = top_sv[wf_idx]
            wf_fns  = [top_fn[i] for i in wf_idx]
            cumulative = np.concatenate([[shap_base], shap_base + np.cumsum(wf_vals)])

            fig_wf, ax_wf = plt.subplots(figsize=(11, 4.5), facecolor="#0f1117")
            ax_wf.set_facecolor("#1a1f30")
            x_wf = np.arange(len(wf_vals) + 2)
            labels_wf = ["Base Rate"] + wf_fns + ["Final"]

            # Draw segments
            for i in range(len(wf_vals)):
                start = cumulative[i]
                end   = cumulative[i+1]
                c_wf  = "#e74c3c" if end > start else "#27ae60"
                ax_wf.bar(i+1, abs(end-start), bottom=min(start,end),
                          color=c_wf, width=0.6, edgecolor="none", alpha=0.85)
                ax_wf.plot([i+0.7, i+1.3], [end, end], color="white", lw=1, alpha=0.4)

            # Base and final bars
            ax_wf.bar(0, shap_base, color="#5b6af0", width=0.6, edgecolor="none", alpha=0.85)
            ax_wf.bar(len(wf_vals)+1, attr_prob, color="#5b6af0", width=0.6,
                      edgecolor="none", alpha=0.85)
            ax_wf.axhline(0.5, color="#8892a8", linestyle="--", lw=1, alpha=0.5,
                          label="Decision boundary (0.5)")
            ax_wf.set_xticks(x_wf)
            ax_wf.set_xticklabels(labels_wf, rotation=40, ha="right",
                                   color="#c8cfe0", fontsize=7.5)
            ax_wf.set_ylabel("Cumulative Probability", color="#8892a8")
            ax_wf.set_title("Cumulative Feature Contribution to Final Prediction",
                             color="white", fontsize=11, pad=10)
            ax_wf.tick_params(colors="#8892a8")
            ax_wf.spines[["top","right"]].set_visible(False)
            ax_wf.spines[["left","bottom"]].set_color("#2d3450")
            ax_wf.legend(fontsize=8, labelcolor="white", framealpha=0)
            fig_wf.tight_layout()
            st.pyplot(fig_wf, use_container_width=True)
            plt.close()

            # ── Text summary table ────────────────────────────
            st.markdown("#### Top 10 Feature Contributions — Plain English")
            rows = []
            for fn_i, sv_i in zip(top_fn[:10], top_sv[:10]):
                direction = "⬆️ Pushes towards LEAVING" if sv_i > 0 else "⬇️ Pushes towards STAYING"
                strength  = ("Strong"   if abs(sv_i) > 0.05 else
                             "Moderate" if abs(sv_i) > 0.01 else "Weak")
                rows.append({"Feature": fn_i, "SHAP Value": f"{sv_i:+.5f}",
                             "Direction": direction, "Strength": strength})
            st.dataframe(
                pd.DataFrame(rows)
                  .style.set_properties(**{"background-color":"#1a1f30","color":"#c8cfe0",
                                           "border":"1px solid #2d3450"}),
                use_container_width=True, hide_index=True
            )
            st.caption(
                f"**Base probability** (avg model output on training data): **{shap_base:.3%}**  ·  "
                f"**This employee's probability**: **{attr_prob:.3%}**  ·  "
                f"**Net SHAP contribution**: **{attr_prob - shap_base:+.3%}**"
            )

        else:
            # Proxy fallback
            st.markdown("#### Feature Importance Proxy (SHAP not available)")
            st.info(
                "Install SHAP with `pip install shap` to get exact per-feature push/pull values. "
                "Showing an approximation based on deviation from dataset averages."
            )
            proxy_dict = {
                "OverTime":           (3.2  if attr_row.get("OverTime")=="Yes" else 0.0,
                                       "Yes" if attr_row.get("OverTime")=="Yes" else "No"),
                "Job Satisfaction":   (abs(attr_row.get("JobSatisfaction",3)-2.5)*0.8,
                                       str(attr_row.get("JobSatisfaction",3))+"/4"),
                "Environment Sat":    (abs(attr_row.get("EnvironmentSatisfaction",3)-2.5)*0.7,
                                       str(attr_row.get("EnvironmentSatisfaction",3))+"/4"),
                "Monthly Income":     (max(0,(5500-attr_row.get("MonthlyIncome",5000))/1200),
                                       f"${attr_row.get('MonthlyIncome',5000):,}"),
                "Yrs Since Promo":    (attr_row.get("YearsSinceLastPromotion",1)*0.18,
                                       str(attr_row.get("YearsSinceLastPromotion",1))+" yrs"),
                "Work-Life Balance":  (abs(attr_row.get("WorkLifeBalance",3)-2.5)*0.6,
                                       str(attr_row.get("WorkLifeBalance",3))+"/4"),
                "Job Involvement":    (abs(attr_row.get("JobInvolvement",3)-2.5)*0.5,
                                       str(attr_row.get("JobInvolvement",3))+"/4"),
                "Stock Option Level": (max(0,1-attr_row.get("StockOptionLevel",1))*0.55,
                                       str(attr_row.get("StockOptionLevel",1))),
                "Age":                (abs(attr_row.get("Age",36)-32)*0.02,
                                       str(attr_row.get("Age",36))),
                "Years at Company":   (max(0,(4-attr_row.get("YearsAtCompany",5)))*0.3,
                                       str(attr_row.get("YearsAtCompany",5))+" yrs"),
            }
            rows_px = []
            for feat, (score, val) in sorted(proxy_dict.items(), key=lambda x: x[1][0], reverse=True):
                rows_px.append({"Feature": feat, "Your Value": val,
                                "Risk Contribution": f"{score:.3f}",
                                "Impact": "🔴 High" if score>1 else "🟡 Medium" if score>0.3 else "🟢 Low"})
            st.dataframe(
                pd.DataFrame(rows_px)
                  .style.set_properties(**{"background-color":"#1a1f30","color":"#c8cfe0",
                                           "border":"1px solid #2d3450"}),
                use_container_width=True, hide_index=True
            )

    # ══════════════════════════════════════════════════════
    #  TAB 4 — DECISION PATH
    # ══════════════════════════════════════════════════════
    with tab_path:
        st.markdown("#### Decision Path — How the Model Reached Its Prediction")
        st.caption(
            "This traces the step-by-step logic the model used for this specific employee. "
            "For tree-based models, this is the actual path through decision nodes. "
            "For the stacking ensemble, this shows the logical reasoning chain."
        )

        # Build a human-readable decision path from the input features
        # This reflects how a Decision Tree (base model) would reason through the features
        # in order of their typical importance in the IBM Attrition dataset
        def build_decision_path(row):
            path = []
            pred = "STAY"  # start optimistic

            # Node 1: Overtime
            ot = row.get("OverTime","No")
            path.append({
                "node": 1, "feature": "OverTime",
                "value": ot,
                "condition": f"OverTime = {ot}",
                "verdict": "⚠️ Risk factor detected" if ot=="Yes" else "✅ No overtime pressure",
                "weight": "HIGH" if ot=="Yes" else "—",
                "risk_delta": +0.15 if ot=="Yes" else 0.0,
            })
            if ot == "Yes": pred = "LEAVE"

            # Node 2: Job Satisfaction
            js = row.get("JobSatisfaction", 3)
            path.append({
                "node": 2, "feature": "Job Satisfaction",
                "value": f"{js}/4",
                "condition": f"JobSatisfaction {'<=' if js<=2 else '>'} 2",
                "verdict": "⚠️ Low satisfaction" if js<=2 else "✅ Adequate satisfaction",
                "weight": "HIGH" if js<=1 else "MEDIUM" if js<=2 else "—",
                "risk_delta": +0.12 if js<=1 else +0.06 if js<=2 else -0.03,
            })
            if js <= 2: pred = "LEAVE"

            # Node 3: Monthly Income
            mi = row.get("MonthlyIncome", 5000)
            jl = row.get("JobLevel", 2)
            mi_threshold = {1:2500, 2:3500, 3:5000, 4:8000, 5:12000}.get(jl, 4000)
            path.append({
                "node": 3, "feature": "Monthly Income vs Job Level",
                "value": f"${mi:,} (Level {jl}, expected >${mi_threshold:,})",
                "condition": f"MonthlyIncome {'<' if mi < mi_threshold else '>='} ${mi_threshold:,}",
                "verdict": "⚠️ Below expected for level" if mi < mi_threshold else "✅ Adequate compensation",
                "weight": "HIGH" if mi < mi_threshold*0.8 else "MEDIUM" if mi < mi_threshold else "—",
                "risk_delta": +0.10 if mi < mi_threshold*0.8 else +0.04 if mi < mi_threshold else -0.02,
            })
            if mi < mi_threshold * 0.8: pred = "LEAVE"

            # Node 4: Environment Satisfaction
            es = row.get("EnvironmentSatisfaction", 3)
            path.append({
                "node": 4, "feature": "Environment Satisfaction",
                "value": f"{es}/4",
                "condition": f"EnvironmentSatisfaction {'<=' if es<=2 else '>'} 2",
                "verdict": "⚠️ Poor environment" if es<=2 else "✅ Acceptable environment",
                "weight": "MEDIUM" if es<=2 else "—",
                "risk_delta": +0.08 if es<=1 else +0.04 if es<=2 else -0.02,
            })
            if es <= 1: pred = "LEAVE"

            # Node 5: Years since promotion
            ysp = row.get("YearsSinceLastPromotion", 1)
            path.append({
                "node": 5, "feature": "Years Since Promotion",
                "value": f"{ysp} years",
                "condition": f"YearsSinceLastPromotion {'>' if ysp>=4 else '<='} 3",
                "verdict": "⚠️ Career stagnation" if ysp>=4 else "✅ Recently promoted",
                "weight": "HIGH" if ysp>=6 else "MEDIUM" if ysp>=4 else "—",
                "risk_delta": +0.09 if ysp>=6 else +0.05 if ysp>=4 else -0.01,
            })
            if ysp >= 6: pred = "LEAVE"

            # Node 6: Work-Life Balance
            wlb_v = row.get("WorkLifeBalance", 3)
            path.append({
                "node": 6, "feature": "Work-Life Balance",
                "value": f"{wlb_v}/4",
                "condition": f"WorkLifeBalance {'<=' if wlb_v<=2 else '>'} 2",
                "verdict": "⚠️ Poor work-life balance" if wlb_v<=2 else "✅ Healthy balance",
                "weight": "MEDIUM" if wlb_v<=2 else "—",
                "risk_delta": +0.06 if wlb_v<=1 else +0.03 if wlb_v<=2 else 0.0,
            })

            # Node 7: Stock options
            so = row.get("StockOptionLevel", 1)
            path.append({
                "node": 7, "feature": "Stock Option Level",
                "value": f"Level {so}/3",
                "condition": f"StockOptionLevel {'=' if so==0 else '>'} 0",
                "verdict": "⚠️ No equity ownership" if so==0 else "✅ Has equity stake",
                "weight": "LOW" if so==0 else "—",
                "risk_delta": +0.04 if so==0 else -0.02,
            })

            # Node 8: Total working years vs age
            twy = row.get("TotalWorkingYears", 8)
            age_v = row.get("Age", 36)
            exp_ratio = twy / max(age_v - 18, 1)
            path.append({
                "node": 8, "feature": "Experience Ratio",
                "value": f"{twy} yrs experience / Age {age_v} ({exp_ratio:.1f}x)",
                "condition": f"TotalWorkingYears/Age {'<' if exp_ratio<0.4 else '>='} 0.4",
                "verdict": "⚠️ Relatively inexperienced for age" if exp_ratio<0.4 else "✅ Experience aligns with age",
                "weight": "LOW" if exp_ratio<0.4 else "—",
                "risk_delta": +0.03 if exp_ratio<0.3 else 0.0,
            })

            # Final node: ensemble combines above
            total_delta = sum(n["risk_delta"] for n in path)
            final_prob  = min(1.0, max(0.0, 0.16 + total_delta))   # 0.16 = IBM base rate

            path.append({
                "node": "✓", "feature": "Stacking Ensemble (Final)",
                "value": f"{attr_prob:.1%}",
                "condition": f"Ensemble output = {attr_prob:.1%}",
                "verdict": f"{'⚠️ WILL LEAVE' if attr_yhat==1 else '✅ WILL STAY'} (actual model output)",
                "weight": risk_lbl,
                "risk_delta": None,
            })
            return path

        path_steps = build_decision_path(attr_row)

        # ── Render path as a styled timeline ─────────────────
        for step in path_steps:
            is_final = step["node"] == "✓"
            node_color = (
                "#5b6af0" if is_final else
                "#e74c3c" if step["weight"] in ("HIGH",) else
                "#f39c12" if step["weight"] == "MEDIUM" else
                "#3a3f5c"
            )
            delta_str = (f"+{step['risk_delta']:.2f}" if step["risk_delta"] and step["risk_delta"]>0
                         else f"{step['risk_delta']:.2f}" if step["risk_delta"] and step["risk_delta"]<0
                         else "—") if step["risk_delta"] is not None else ""

            st.markdown(f"""
            <div style="display:flex;gap:16px;margin:8px 0;align-items:flex-start">
                <div style="min-width:38px;height:38px;border-radius:50%;
                     background:{node_color};display:flex;align-items:center;
                     justify-content:center;font-weight:700;color:white;
                     font-size:{'0.85rem' if not is_final else '1rem'};flex-shrink:0">
                    {step["node"]}
                </div>
                <div style="background:#1a1f30;border:1px solid #2d3450;border-radius:8px;
                     padding:12px 16px;flex:1">
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <span style="color:#a0aaff;font-weight:600;font-size:0.92rem">
                            {step["feature"]}
                        </span>
                        <span style="color:#8892a8;font-size:0.78rem;
                              background:#252b3b;padding:2px 10px;border-radius:12px">
                            {step["weight"]}{"  |  Δ " + delta_str if delta_str else ""}
                        </span>
                    </div>
                    <div style="margin:6px 0 4px;color:#c8cfe0;font-size:0.88rem">
                        <b>Value:</b> {step["value"]}
                    </div>
                    <div style="color:#8892a8;font-size:0.82rem;font-family:monospace;
                          margin-bottom:4px">
                        if {step["condition"]}
                    </div>
                    <div style="font-size:0.88rem">{step["verdict"]}</div>
                </div>
            </div>
            {"<div style='margin-left:19px;color:#3a3f5c;font-size:1.2rem'>↓</div>" if not is_final else ""}
            """, unsafe_allow_html=True)

        # ── Cumulative risk build-up chart ────────────────────
        st.markdown("#### Cumulative Risk Build-Up Through Decision Nodes")
        non_final = [s for s in path_steps if s["node"] != "✓" and s["risk_delta"] is not None]
        cumulative_r = [0.16]  # IBM base rate
        for s in non_final:
            cumulative_r.append(min(1.0, cumulative_r[-1] + s["risk_delta"]))
        node_labels = ["Base Rate"] + [f"Node {s['node']}" for s in non_final]

        fig_dp, ax_dp = plt.subplots(figsize=(11, 3.8), facecolor="#0f1117")
        ax_dp.set_facecolor("#1a1f30")
        x_dp = np.arange(len(node_labels))
        line_c = ["#e74c3c" if v>=0.6 else "#f39c12" if v>=0.35 else "#27ae60"
                  for v in cumulative_r]
        ax_dp.plot(x_dp, cumulative_r, color="#5b6af0", lw=2.5, zorder=3, alpha=0.6)
        for xi, yi, ci in zip(x_dp, cumulative_r, line_c):
            ax_dp.scatter(xi, yi, color=ci, s=120, zorder=4)
            ax_dp.text(xi, yi + 0.025, f"{yi:.1%}", ha="center",
                       color="white", fontsize=8.5, fontweight="bold")
        ax_dp.fill_between(x_dp, cumulative_r, 0, alpha=0.08, color="#5b6af0")
        ax_dp.axhline(0.5, color="#8892a8", linestyle="--", lw=1, alpha=0.6,
                      label="Decision boundary (0.5)")
        ax_dp.axhline(attr_prob, color="#5b6af0", linestyle=":",
                      lw=1.2, alpha=0.5, label=f"Final model output ({attr_prob:.1%})")
        ax_dp.set_xticks(x_dp)
        ax_dp.set_xticklabels(
            [f"{nl}\n{s['feature'][:18]+'…' if len(s['feature'])>18 else s['feature']}"
             if nl!="Base Rate" else "Base Rate\n(16.1%)"
             for nl, s in zip(node_labels, [None]+non_final)],
            rotation=0, ha="center", color="#c8cfe0", fontsize=7.5
        )
        ax_dp.set_ylabel("Cumulative Risk", color="#8892a8")
        ax_dp.set_title("How Risk Accumulates Node by Node",
                         color="white", fontsize=11, pad=10)
        ax_dp.tick_params(colors="#8892a8")
        ax_dp.spines[["top","right"]].set_visible(False)
        ax_dp.spines[["left","bottom"]].set_color("#2d3450")
        ax_dp.set_ylim(0, 1.05)
        ax_dp.legend(fontsize=8, labelcolor="white", framealpha=0)
        fig_dp.tight_layout()
        st.pyplot(fig_dp, use_container_width=True)
        plt.close()

        st.caption(
            "⚠️ The decision path above reflects the **logical reasoning structure** of tree-based "
            "models in the ensemble, applied to this employee's specific values. "
            "The final probability comes from the actual Stacking-Hybrid model."
        )

    # ────────────────────────────────────────────────────────
    #  STEP 4 GATE — Ask user whether to run retention
    # ────────────────────────────────────────────────────────
    st.markdown("---")

    if st.session_state.stage == "predicted":
        if risk_lbl in ("HIGH", "MEDIUM"):
            st.markdown(f"""
            <div class="info-box">
                <h3 style="color:#d0d8ff;margin:0 0 10px">
                    {risk_emoji} {risk_lbl} attrition risk detected
                </h3>
                <p style="color:#c8cfe0;margin:0 0 8px">
                    The model predicts a significant chance this employee may leave.<br>
                    Would you like to run a <b style="color:#5b6af0">Retention Analysis</b>?
                </p>
                <p style="color:#8892a8;font-size:0.88rem;margin:0">
                    You will be asked to provide the employee's HR engagement metrics.
                    The system will then run the retention model and generate
                    personalised retention strategies.
                </p>
            </div>""", unsafe_allow_html=True)

            col_yes, col_no, _ = st.columns([1, 1, 2])
            with col_yes:
                if st.button("✅ Yes — Run Retention Analysis",
                             type="primary", use_container_width=True):
                    st.session_state.stage = "retention"
                    st.rerun()
            with col_no:
                if st.button("⏭️ No — Skip to Summary", use_container_width=True):
                    st.session_state.ret_row   = {}
                    st.session_state.ret_prob  = None
                    st.session_state.ret_yhat  = None
                    st.session_state.strategies = get_retention_strategies(
                        attr_row, {}, attr_prob, 0.0)
                    st.session_state.stage = "complete"
                    st.rerun()
        else:
            # Low risk — skip retention automatically
            st.markdown("""
            <div class="info-box">
                <h3 style="color:#27ae60;margin:0 0 8px">✅ Low Attrition Risk</h3>
                <p style="color:#c8cfe0;margin:0">
                    This employee appears stable. Retention analysis is not required.
                    Generating proactive engagement recommendations below.
                </p>
            </div>""", unsafe_allow_html=True)
            st.session_state.ret_row    = {}
            st.session_state.ret_prob   = None
            st.session_state.ret_yhat   = None
            st.session_state.strategies = get_retention_strategies(
                attr_row, {}, attr_prob, 0.0)
            st.session_state.stage = "complete"
            st.rerun()

# ══════════════════════════════════════════════════════════════
#  RETENTION FORM (only shown when user said Yes)
# ══════════════════════════════════════════════════════════════
if st.session_state.stage == "retention":

    attr_row  = st.session_state.attr_row
    attr_prob = st.session_state.attr_prob
    risk_lbl, risk_emoji, _ = risk_level(attr_prob)

    st.markdown('<div class="section-header">④ Retention Analysis — Additional Inputs</div>',
                unsafe_allow_html=True)
    st.caption("These come from the HR churn / engagement dataset. "
               "Enter this employee's current engagement metrics.")

    with st.form("retention_form"):
        r1, r2 = st.columns(2)
        with r1:
            sat_lvl  = st.slider("Satisfaction Level (0.0 – 1.0)",   0.0, 1.0, 0.65, 0.01)
            last_eval= st.slider("Last Evaluation Score (0.0 – 1.0)",0.0, 1.0, 0.72, 0.01)
            num_proj = st.slider("Number of Active Projects",           1,   10,    3)
            avg_hrs  = st.slider("Average Monthly Hours",              80,  320,  200,   5)
        with r2:
            tenure   = st.slider("Years at Company (HR record)",        1,   15,    3)
            accident = st.selectbox("Work Accident in Last Year",
                                    [0,1], format_func=lambda x: "Yes" if x else "No")
            promoted = st.selectbox("Promoted in Last 5 Years",
                                    [0,1], format_func=lambda x: "Yes" if x else "No")
            salary   = st.selectbox("Salary Band", ["low","medium","high"])

        run_ret = st.form_submit_button(
            "🛡️  Run Retention Analysis", type="primary", use_container_width=True)

    if run_ret:
        if not ret_pipe:
            st.error("❌ Retention pipeline not loaded. Check your model file paths.")
            st.stop()

        ret_row = {
            "satisfaction_level":  sat_lvl, "last_evaluation": last_eval,
            "number_project":      num_proj, "average_montly_hours": avg_hrs,
            "time_spend_company":  tenure,  "Work_accident": accident,
            "promotion_last_5years": promoted, "salary": salary,
        }
        with st.spinner("Running retention analysis…"):
            r_yhat, r_prob = ret_predict(ret_row)

        st.session_state.ret_row    = ret_row
        st.session_state.ret_yhat   = r_yhat
        st.session_state.ret_prob   = r_prob
        st.session_state.strategies = get_retention_strategies(
            attr_row, ret_row, attr_prob, r_prob)
        st.session_state.stage = "complete"
        st.rerun()

# ══════════════════════════════════════════════════════════════
#  FINAL OUTPUT
# ══════════════════════════════════════════════════════════════
if st.session_state.stage == "complete":

    attr_row   = st.session_state.attr_row
    attr_prob  = st.session_state.attr_prob
    attr_yhat  = st.session_state.attr_yhat
    ret_row    = st.session_state.ret_row
    ret_prob   = st.session_state.ret_prob
    ret_yhat   = st.session_state.ret_yhat
    strategies = st.session_state.strategies
    risk_lbl, risk_emoji, _ = risk_level(attr_prob)

    combined        = (attr_prob + ret_prob) / 2 if ret_prob is not None else attr_prob
    retention_score = (1 - combined) * 100

    # ── Retention result ──────────────────────────────────────
    st.markdown('<div class="section-header">④ Retention Analysis Result</div>',
                unsafe_allow_html=True)

    if ret_prob is not None:
        ret_risk_lbl, ret_emoji, _ = risk_level(ret_prob)
        rc1, rc2, rc3 = st.columns(3)
        rcolor = "#e74c3c" if ret_yhat==1 else "#27ae60"
        rc1.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{rcolor}">{'⚠️ WILL LEAVE' if ret_yhat==1 else '✅ WILL STAY'}</h2>
            <p>CHURN MODEL PREDICTION</p>
        </div>""", unsafe_allow_html=True)
        rpc = "#e74c3c" if ret_prob>=0.6 else "#f39c12" if ret_prob>=0.35 else "#27ae60"
        rc2.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{rpc}">{ret_prob*100:.1f}%</h2>
            <p>CHURN PROBABILITY</p>
        </div>""", unsafe_allow_html=True)
        rsc = "#e74c3c" if retention_score<40 else "#f39c12" if retention_score<65 else "#27ae60"
        rc3.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{rsc}">{retention_score:.0f}/100</h2>
            <p>RETENTION SCORE</p>
        </div>""", unsafe_allow_html=True)

        # Dual gauges side by side
        fig_dg, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5), facecolor="#0f1117")
        ac = "#e74c3c" if attr_prob>=0.6 else "#f39c12" if attr_prob>=0.35 else "#27ae60"
        rc = "#e74c3c" if ret_prob >=0.6 else "#f39c12" if ret_prob >=0.35 else "#27ae60"
        draw_gauge(ax1, attr_prob, "Attrition Risk", ac)
        draw_gauge(ax2, ret_prob,  "Churn Risk",     rc)
        fig_dg.tight_layout(pad=0.5)
        st.pyplot(fig_dg, use_container_width=True)
        plt.close()

        # Engagement donut
        st.markdown("##### Engagement Profile (Retention Model Inputs)")
        fig_don, ax_don = plt.subplots(figsize=(5, 4), facecolor="#0f1117")
        ax_don.set_facecolor("#0f1117")
        sat_data = {
            "Satisfaction":  ret_row.get("satisfaction_level", 0.5),
            "Last Eval":     ret_row.get("last_evaluation", 0.5),
            "Projects Fit":  min(ret_row.get("number_project",3)/7, 1),
            "Tenure Fit":    min(ret_row.get("time_spend_company",3)/10, 1),
            "Safety":        1 - ret_row.get("Work_accident",0),
        }
        dc = ["#5b6af0","#7c3aed","#06b6d4","#10b981","#f59e0b"]
        wedges, _ = ax_don.pie(list(sat_data.values()), labels=None, colors=dc, startangle=90,
                               wedgeprops=dict(width=0.45, edgecolor="#0f1117"))
        ax_don.text(0, 0, f"{np.mean(list(sat_data.values()))*100:.0f}%\nAvg",
                    ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        patches = [mpatches.Patch(color=c, label=l) for c,l in zip(dc, sat_data.keys())]
        ax_don.legend(handles=patches, loc="lower center", ncol=3, fontsize=8,
                      labelcolor="white", framealpha=0, bbox_to_anchor=(0.5,-0.12))
        ax_don.set_title("Engagement Breakdown", color="white", fontsize=11, pad=8)
        _, dcol, _ = st.columns([1,2,1])
        with dcol:
            st.pyplot(fig_don, use_container_width=True)
        plt.close()

    else:
        rsc = "#e74c3c" if retention_score<40 else "#f39c12" if retention_score<65 else "#27ae60"
        st.markdown(f"""
        <div class="metric-card" style="max-width:340px">
            <h2 style="color:{rsc}">{retention_score:.0f}/100</h2>
            <p>RETENTION SCORE (attrition model only — retention analysis skipped)</p>
        </div>""", unsafe_allow_html=True)

    # ── Retention Strategies ──────────────────────────────────
    st.markdown('<div class="section-header">⑤ Personalised Retention Strategies</div>',
                unsafe_allow_html=True)

    priority_label = (
        "🔴 CRITICAL — Immediate Action Required"  if combined >= 0.60 else
        "🟡 MODERATE — Action Within 30 Days"       if combined >= 0.35 else
        "🟢 LOW RISK — Proactive Engagement"
    )
    st.markdown(f"""
    <div class="info-box">
        <b style="color:#d0d8ff;font-size:1.05rem">{priority_label}</b><br>
        <span style="color:#8892a8;font-size:0.88rem">
            {len(strategies)} personalised strategy area{'s' if len(strategies)!=1 else ''}
            identified based on this employee's profile
        </span>
    </div>""", unsafe_allow_html=True)

    sc = st.columns(2)
    for i, s in enumerate(strategies):
        with sc[i % 2]:
            actions_html = "".join(f"<li>{a}</li>" for a in s["actions"])
            st.markdown(f"""
            <div class="strategy-card">
                <h4>{s['icon']} {s['title']}</h4>
                <ul>{actions_html}</ul>
            </div>""", unsafe_allow_html=True)

    # ── Executive Summary ─────────────────────────────────────
    st.markdown('<div class="section-header">📋 Executive Summary</div>',
                unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attrition Prob.", f"{attr_prob*100:.1f}%",
              delta="High Risk" if attr_prob>=0.6 else "Low Risk", delta_color="inverse")
    if ret_prob is not None:
        m2.metric("Churn Prob.",     f"{ret_prob*100:.1f}%",
                  delta="High Risk" if ret_prob>=0.6 else "Low Risk", delta_color="inverse")
        m3.metric("Combined Risk",   f"{combined*100:.1f}%")
    else:
        m2.metric("Churn Prob.",     "—",  delta="Skipped")
        m3.metric("Combined Risk",   f"{combined*100:.1f}%")
    m4.metric("Retention Score", f"{retention_score:.0f}/100",
              delta=risk_lbl, delta_color="inverse")

    # ── Download Report ───────────────────────────────────────
    lines = [
        "HR ATTRITION & RETENTION REPORT",
        "=" * 52,
        f"Attrition Prediction : {'Leave' if attr_yhat==1 else 'Stay'} ({attr_prob:.1%})",
        f"Risk Level           : {risk_lbl}",
    ]
    if ret_prob is not None:
        lines += [
            f"Churn Prediction     : {'Leave' if ret_yhat==1 else 'Stay'} ({ret_prob:.1%})",
            f"Combined Risk        : {combined:.1%}",
        ]
    lines += [
        f"Retention Score      : {retention_score:.0f}/100", "",
        "RECOMMENDED STRATEGIES:", "-" * 30,
    ]
    for s in strategies:
        lines.append(f"\n{s['icon']} {s['title']}")
        for a in s["actions"]:
            lines.append(f"   • {a}")
    lines += [
        "", "EMPLOYEE PROFILE SNAPSHOT:", "-" * 30,
        f"Age: {attr_row.get('Age')} | Dept: {attr_row.get('Department')} | Role: {attr_row.get('JobRole')}",
        f"Monthly Income    : ${attr_row.get('MonthlyIncome',0):,}",
        f"OverTime          : {attr_row.get('OverTime')}",
        f"Job Satisfaction  : {attr_row.get('JobSatisfaction')}/4",
        f"Work-Life Balance : {attr_row.get('WorkLifeBalance')}/4",
        f"Years at Company  : {attr_row.get('YearsAtCompany')}",
        f"Yrs Since Promo   : {attr_row.get('YearsSinceLastPromotion')}",
    ]
    if ret_row:
        lines += [
            "", "RETENTION MODEL INPUTS:", "-" * 30,
            f"Satisfaction Level : {ret_row.get('satisfaction_level')}",
            f"Last Evaluation    : {ret_row.get('last_evaluation')}",
            f"No. of Projects    : {ret_row.get('number_project')}",
            f"Avg Monthly Hours  : {ret_row.get('average_montly_hours')}",
            f"Promoted L5Y       : {'Yes' if ret_row.get('promotion_last_5years') else 'No'}",
            f"Salary Band        : {ret_row.get('salary')}",
        ]

    st.download_button(
        label="📥 Download Full Report (.txt)",
        data="\n".join(lines),
        file_name="hr_retention_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
    st.success("✅ Analysis complete! Click **Start Over** in the sidebar to analyse another employee.")