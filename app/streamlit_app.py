from pathlib import Path
import html
import joblib
import numpy as np
import streamlit as st
from lime.lime_text import LimeTextExplainer

MODEL_DIR = Path("models")
VEC_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
LOGREG_PATH = MODEL_DIR / "logreg_phishing_model.joblib"
SVM_PATH = MODEL_DIR / "linear_svm_phishing_model.joblib"
TACTICS_PATH = MODEL_DIR / "tactics_classifier.joblib"

st.set_page_config(
    page_title="PhishGuard AI | Email Intelligence",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLES = {
    "Phishing · Urgency + credentials": (
        "Subject: Urgent Account Verification Required\n"
        "Your account will be suspended within 24 hours unless you verify "
        "your password and security details immediately at URL_TOKEN."
    ),
    "Legitimate · Workplace meeting": (
        "Subject: Weekly Project Sync Notes\n"
        "Hi team, thanks for joining today's meeting. Please review the "
        "updated timeline in the shared folder before Thursday and let me "
        "know if you have any questions."
    ),
    "Legitimate · Assignment reminder": (
        "Subject: Reminder: Submit your course assignment today\n"
        "Hello students, please remember that the final project report is "
        "due tonight at 11:59 PM. Upload your PDF on the university portal "
        "before the deadline."
    ),
    "Phishing · Financial reward": (
        "Subject: CONFIDENTIAL FUNDS TRANSFER\n"
        "Dear Sir/Madam, I am the audit manager at the bank and would like "
        "to assist you in transferring $12.5 million USD into your account "
        "for mutual benefit. Reply immediately."
    ),
}

TACTIC_LABELS = {
    "tactic_urgency": "Urgency",
    "tactic_fear_threat": "Fear / Threat",
    "tactic_impersonation": "Impersonation",
    "tactic_reward_offer": "Reward / Offer",
    "tactic_credential_request": "Credential Request",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
      --page: #F7F8FA;
      --paper: #FFFFFF;
      --paper-soft: #F1F3F6;
      --ink: #1E293B;
      --ink-soft: #475569;
      --muted: #64748B;
      --line: #E2E8F0;
      --accent: #1E3A5F;
      --accent-soft: #E8EEF5;
      --teal: #2E6F65;
      --red: #C2594B;
      --red-pale: #FDF1EF;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
      color: var(--ink);
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
      background: var(--page) !important;
      color: var(--ink) !important;
    }

    [data-testid="stHeader"] {
      border-bottom: 1px solid var(--line);
    }

    .block-container {
      max-width: 1360px;
      padding: 1.3rem 2.4rem 3rem;
    }

    [data-testid="stSidebar"] {
      background: var(--paper-soft) !important;
      border-right: 1px solid var(--line) !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stSidebar"] * { color: var(--ink) !important; }

    .brand {
      display:flex; align-items:center; gap:11px; margin-bottom:1.5rem;
    }
    .brand-icon {
      width:38px; height:38px; border-radius:12px;
      background:var(--accent); color:#FFFFFF !important;
      display:grid; place-items:center; font-size:1.15rem;
    }
    .brand-name { font-size:1.02rem; font-weight:700; letter-spacing:-.03em; color:var(--ink); }
    .brand-caption {
      font-size:.63rem; color:var(--muted); letter-spacing:.11em;
      text-transform:uppercase; margin-top:2px;
    }
    .side-label {
      color:var(--muted); font-size:.64rem; font-weight:700;
      letter-spacing:.13em; text-transform:uppercase; margin:1.1rem 0 .5rem;
    }
    .topline {
      display:flex; justify-content:space-between; align-items:center;
      padding-bottom:.9rem; border-bottom:1px solid var(--line);
      color:var(--muted); font-size:.7rem; letter-spacing:.08em;
      text-transform:uppercase;
    }
    .online {
      display:inline-flex; align-items:center; gap:7px;
      color:var(--teal); font-size:.68rem; font-weight:700;
    }
    .online-dot {
      width:7px; height:7px; border-radius:50%; background:var(--teal);
      display:inline-block;
    }
    .hero {
      display:grid; grid-template-columns:1.5fr .5fr; gap:2rem;
      align-items:end; padding:2.2rem 0 1.8rem;
    }
    .eyebrow {
      color:var(--accent); font-size:.66rem; font-weight:700;
      letter-spacing:.15em; text-transform:uppercase;
    }
    .hero-title {
      font-family:'Playfair Display', Georgia, serif;
      font-size:clamp(2.6rem,4.8vw,4.4rem); line-height:1.05;
      letter-spacing:-.04em; font-weight:600; margin:.65rem 0 .8rem;
      color:var(--ink);
    }
    .hero-title em { color:var(--accent); font-style:normal; }
    .hero-copy {
      max-width:600px; color:var(--ink-soft); font-size:.92rem; line-height:1.75;
    }
    .hero-aside {
      border-left:2px solid var(--accent); padding:.25rem 0 .25rem 1rem;
      color:var(--muted); font-size:.74rem; line-height:1.9;
    }
    .hero-aside strong { color:var(--ink); font-weight:700; }

    .section-row {
      display:flex; align-items:center; gap:12px; margin:2rem 0 1rem;
    }
    .section-number {
      color:var(--accent); font-size:.72rem; font-weight:700; letter-spacing:.08em;
    }
    .section-name {
      color:var(--ink); font-size:.72rem; font-weight:700;
      letter-spacing:.12em; text-transform:uppercase;
    }
    .section-line { height:1px; background:var(--line); flex:1; }

    .card-box {
      background:var(--paper);
      border:1px solid var(--line);
      border-radius:15px;
      padding:1.3rem 1.4rem;
      box-shadow:0 5px 18px rgba(15,23,42,.03);
      margin-bottom:.75rem;
    }
    .card-soft {
      background:var(--paper-soft);
      border:1px solid var(--line);
      border-radius:15px;
      padding:1.3rem 1.4rem;
      margin-bottom:.75rem;
    }
    .card-label {
      color:var(--muted); font-size:.64rem; font-weight:700;
      letter-spacing:.13em; text-transform:uppercase; margin-bottom:.45rem;
    }
    .card-title {
      font-family:'Playfair Display', Georgia, serif;
      font-size:1.45rem; color:var(--ink); margin-bottom:.3rem;
    }
    .card-copy { color:var(--ink-soft); font-size:.8rem; line-height:1.6; margin-bottom:.8rem; }

    div[data-baseweb="select"] > div {
      background-color:var(--paper) !important;
      border-color:var(--line) !important;
      color:var(--ink) !important;
    }
    div[data-baseweb="select"] span {
      color:var(--ink) !important;
    }
    ul[role="listbox"] {
      background-color:var(--paper) !important;
      color:var(--ink) !important;
    }
    li[role="option"] {
      color:var(--ink) !important;
      background-color:var(--paper) !important;
    }
    li[role="option"]:hover {
      background-color:var(--accent-soft) !important;
    }

    .stTextArea textarea {
      background:#FAFBFD !important;
      color:var(--ink) !important;
      border:1px solid var(--line) !important;
      border-radius:10px !important;
      font-family:'DM Sans',sans-serif !important;
      font-size:.86rem !important;
      line-height:1.7 !important;
    }
    .stTextArea textarea:focus {
      border-color:var(--accent) !important;
      box-shadow:0 0 0 1px var(--accent) !important;
    }

    .stButton button[kind="primary"] {
      background:var(--accent) !important;
      color:#FFFFFF !important;
      border:1px solid var(--accent) !important;
      border-radius:9px;
      min-height:43px;
      font-weight:700;
    }
    .stButton button[kind="primary"] * {
      color:#FFFFFF !important;
    }
    .stButton button[kind="primary"]:hover {
      background:#2A4E7D !important;
      border-color:#2A4E7D !important;
    }

    [data-testid="stExpander"] {
      background:var(--paper) !important;
      border:1px solid var(--line) !important;
      border-radius:12px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
      background:var(--paper) !important;
      color:var(--ink) !important;
    }

    .verdict {
      background:var(--paper); border:1px solid var(--line); border-radius:15px;
      padding:1.35rem 1.45rem;
    }
    .verdict-danger { border-left:4px solid var(--red); }
    .verdict-safe { border-left:4px solid var(--teal); }
    .verdict-overline {
      color:var(--muted); font-size:.64rem; font-weight:700;
      letter-spacing:.13em; text-transform:uppercase;
    }
    .verdict-word {
      font-family:'Playfair Display',Georgia,serif;
      font-size:1.85rem; font-weight:600; margin:.35rem 0 .4rem;
    }
    .verdict-danger .verdict-word { color:var(--red); }
    .verdict-safe .verdict-word { color:var(--teal); }
    .verdict-description { color:var(--ink-soft); font-size:.8rem; line-height:1.65; }
    .probability-line {
      height:6px; border-radius:20px; background:var(--paper-soft);
      overflow:hidden; margin:1rem 0 .5rem;
    }
    .probability-fill { height:100%; border-radius:20px; }

    .tag {
      display:inline-block; padding:5px 10px; border-radius:6px;
      background:var(--accent-soft); color:var(--accent); border:1px solid #CBD8E8;
      font-size:.7rem; font-weight:700; margin:4px 4px 6px 0;
    }
    .tag-risk {
      background:var(--red-pale); border-color:#F2D0C9; color:var(--red);
    }
    .tactic-head {
      display:flex; justify-content:space-between; gap:10px;
      margin:.85rem 0 .35rem; font-size:.78rem; color:var(--ink);
    }
    .tactic-head span { color:var(--muted); font-size:.7rem; }
    .bar-track {
      height:6px; border-radius:10px; background:var(--paper-soft); overflow:hidden;
    }
    .bar-fill { height:100%; border-radius:10px; background:var(--accent); }

    .lime-row {
      display:grid; grid-template-columns:110px 1fr 64px;
      align-items:center; gap:10px; margin:.78rem 0;
    }
    .lime-term { color:var(--ink); font-size:.74rem; font-weight:500; overflow-wrap:anywhere; }
    .lime-track { height:7px; border-radius:10px; background:var(--paper-soft); overflow:hidden; }
    .lime-pos { height:100%; background:var(--red); border-radius:10px; }
    .lime-neg { height:100%; background:var(--teal); border-radius:10px; }
    .lime-value { color:var(--ink-soft); font-size:.7rem; text-align:right; font-variant-numeric:tabular-nums; }

    .pipeline-item {
      display:flex; gap:10px; align-items:flex-start;
      padding:.6rem 0; border-bottom:1px solid var(--line);
    }
    .pipeline-item:last-child { border-bottom:0; }
    .pipeline-num { color:var(--accent); font-size:.7rem; font-weight:700; padding-top:2px; }
    .pipeline-name { font-size:.78rem; font-weight:700; color:var(--ink); }
    .pipeline-detail { color:var(--muted); font-size:.7rem; margin-top:2px; }

    .empty-state {
      text-align:center; padding:2.2rem 1rem;
      background:var(--paper); border:1px dashed #CBD5E1;
      border-radius:15px;
    }
    .empty-icon { color:var(--accent); font-size:1.6rem; margin-bottom:.4rem; }
    .empty-title { font-family:'Playfair Display',Georgia,serif; font-size:1.25rem; color:var(--ink); }
    .empty-copy { color:var(--muted); font-size:.78rem; margin-top:.35rem; }
    .fine-print { color:var(--muted); font-size:.7rem; line-height:1.6; }

    .footer {
      display:flex; justify-content:space-between; gap:10px;
      border-top:1px solid var(--line); margin-top:2.5rem;
      padding-top:1rem; color:var(--muted); font-size:.66rem;
      letter-spacing:.07em; text-transform:uppercase;
    }

    @media(max-width:850px) {
      .block-container { padding:1rem 1rem 2rem; }
      .hero { grid-template-columns:1fr; gap:1rem; }
      .lime-row { grid-template-columns:80px 1fr 56px; }
      .footer { flex-direction:column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(VEC_PATH)
    logreg = joblib.load(LOGREG_PATH)
    svm = joblib.load(SVM_PATH) if SVM_PATH.exists() else None
    tactics_bundle = joblib.load(TACTICS_PATH) if TACTICS_PATH.exists() else None
    return vectorizer, logreg, svm, tactics_bundle


try:
    vectorizer, logreg, svm, tactics_bundle = load_artifacts()
    models_loaded = True
    model_error = None
except Exception as exc:
    vectorizer = logreg = svm = tactics_bundle = None
    models_loaded = False
    model_error = str(exc)


def get_tactic_probabilities(classifier, vector, predictions, columns):
    raw = classifier.predict_proba(vector)
    values = []

    if isinstance(raw, list):
        estimators = getattr(classifier, "estimators_", [])
        for index, class_probs in enumerate(raw):
            classes = getattr(estimators[index], "classes_", np.array([0, 1]))
            positive_indices = np.where(np.asarray(classes) == 1)[0]
            values.append(
                float(class_probs[0][positive_indices[0]])
                if len(positive_indices) else 0.0
            )
    else:
        array = np.asarray(raw)
        if array.ndim == 2:
            values = array[0].astype(float).tolist()
        elif array.ndim == 3:
            values = array[0, :, 1].astype(float).tolist()
        else:
            values = array.astype(float).reshape(-1).tolist()

    if len(values) != len(columns):
        values = [float(flag) for flag in predictions]

    return values


def analyze_email(email_text, num_features):
    cleaned = email_text.strip()
    if not cleaned:
        raise ValueError("Please enter email text before analysis.")
    cleaned = cleaned[:15000]

    vector = vectorizer.transform([cleaned])

    probabilities = logreg.predict_proba(vector)[0]
    prediction = int(np.argmax(probabilities))
    phishing_probability = float(probabilities[1])
    legitimate_probability = float(probabilities[0])

    svm_prediction = int(svm.predict(vector)[0]) if svm is not None else None
    svm_score = float(svm.decision_function(vector)[0]) if svm is not None else None

    tactic_predictions = None
    tactic_probabilities = None
    tactic_columns = None
    active_tactics = []

    if tactics_bundle is not None:
        tactic_vector = tactics_bundle["vectorizer"].transform([cleaned])
        classifier = tactics_bundle["classifier"]
        tactic_columns = tactics_bundle["tactic_cols"]
        tactic_predictions = classifier.predict(tactic_vector)[0]
        tactic_probabilities = get_tactic_probabilities(
            classifier, tactic_vector, tactic_predictions, tactic_columns
        )
        active_tactics = [
            TACTIC_LABELS.get(column, column)
            for column, flag in zip(tactic_columns, tactic_predictions)
            if int(flag) == 1
        ]

    def predict_proba_fn(texts):
        return logreg.predict_proba(vectorizer.transform(texts))

    explainer = LimeTextExplainer(class_names=["Legitimate (0)", "Phishing (1)"])
    explanation = explainer.explain_instance(
        cleaned,
        predict_proba_fn,
        labels=(1,),
        num_features=num_features,
        num_samples=500,
    )

    return {
        "email": cleaned,
        "prediction": prediction,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability,
        "svm_prediction": svm_prediction,
        "svm_score": svm_score,
        "tactic_predictions": tactic_predictions,
        "tactic_probabilities": tactic_probabilities,
        "tactic_columns": tactic_columns,
        "active_tactics": active_tactics,
        "lime_terms": explanation.as_list(label=1),
    }


def section(number, title):
    st.markdown(
        f"""
        <div class="section-row">
          <span class="section-number">{number}</span>
          <span class="section-name">{title}</span>
          <span class="section-line"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if "email_text" not in st.session_state:
    st.session_state.email_text = SAMPLES["Phishing · Urgency + credentials"]
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None


def load_selected_sample():
    st.session_state.email_text = SAMPLES[st.session_state.sample_choice]


with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-icon">✳</div>
          <div>
            <div class="brand-name">PhishGuard AI</div>
            <div class="brand-caption">Email intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    st.markdown("✳ &nbsp; **Email analysis**")
    st.markdown("⌁ &nbsp; Model explainability")
    st.markdown("◌ &nbsp; Detection insights")
    st.divider()
    st.markdown('<div class="side-label">Try a sample</div>', unsafe_allow_html=True)
    st.selectbox(
        "Sample email",
        list(SAMPLES.keys()),
        key="sample_choice",
        on_change=load_selected_sample,
        label_visibility="collapsed",
    )
    num_features = st.slider("LIME terms", min_value=4, max_value=12, value=8)
    st.divider()
    st.markdown('<div class="side-label">Model availability</div>', unsafe_allow_html=True)
    if models_loaded:
        st.markdown("🔵 &nbsp; **Logistic Regression**")
        st.markdown("🔵 &nbsp; **Linear SVM**" if svm is not None else "⚪ &nbsp; Linear SVM unavailable")
        st.markdown(
            "🔵 &nbsp; **Tactics classifier**"
            if tactics_bundle is not None
            else "⚪ &nbsp; Tactics classifier unavailable"
        )
    else:
        st.error("Unable to load model artifacts.")
        st.caption(model_error)
    st.markdown(
        """
        <div style="margin-top:2rem;color:#64748B;font-size:.65rem;line-height:1.8;">
          PRIVATE WORKSPACE<br>
          ACADEMIC NLP PROTOTYPE<br>
          BUILD 01.0
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="topline">
      <span>PHISHGUARD &nbsp; / &nbsp; EMAIL INTELLIGENCE</span>
      <span class="online"><span class="online-dot"></span> ANALYSIS SYSTEM READY</span>
    </div>
    <div class="hero">
      <div>
        <div class="eyebrow">A clearer view of what's in your inbox</div>
        <div class="hero-title">Look closer.<br><em>Stay certain.</em></div>
        <div class="hero-copy">
          Understand suspicious messages with machine learning.
          See the classification, explore social engineering tactics,
          and learn which words influenced the result.
        </div>
      </div>
      <div class="hero-aside">
        <strong>EMAIL SECURITY, EXPLAINED.</strong><br>
        Binary classification<br>
        Multi-label tactic detection<br>
        Local model attribution
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


section("01", "Inspect a message")

input_col, info_col = st.columns([1.55, 0.75], gap="large")

with input_col:
    st.markdown(
        """
        <div class="card-box">
          <div class="card-label">Message content</div>
          <div class="card-title">What would you like to check?</div>
          <div class="card-copy">Paste the email subject and body below. For this prototype, the classifier analyzes the text you provide.</div>
        """,
        unsafe_allow_html=True,
    )
    email_text = st.text_area(
        "Email subject and body",
        key="email_text",
        height=180,
        label_visibility="collapsed",
        placeholder="Subject: ...\n\nPaste the email body here...",
    )
    action_col, hint_col = st.columns([1, 1.6], vertical_alignment="center")
    with action_col:
        analyze_clicked = st.button(
            "Analyze email  →",
            type="primary",
            use_container_width=True,
            disabled=not models_loaded,
        )
    with hint_col:
        st.markdown(
            '<div class="fine-print">Up to 15,000 characters per analysis</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

with info_col:
    steps_html = "".join(
        f"""
        <div class="pipeline-item">
          <div class="pipeline-num">{num}</div>
          <div><div class="pipeline-name">{title}</div>
          <div class="pipeline-detail">{detail}</div></div>
        </div>
        """
        for num, title, detail in [
            ("01", "Classify", "Logistic Regression"),
            ("02", "Cross-check", "Linear SVM"),
            ("03", "Identify", "Social engineering tactics"),
            ("04", "Explain", "LIME word attribution"),
        ]
    )
    st.markdown(
        f"""
        <div class="card-soft">
          <div class="card-label">How the analysis works</div>
          <div style="font-weight:700;margin-bottom:.4rem;">Four complementary views</div>
          {steps_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


if not models_loaded:
    st.error("Model loading failed. Confirm that the expected joblib files exist in the models/ directory.")

if analyze_clicked and models_loaded:
    try:
        if not email_text.strip():
            st.warning("Please enter an email before starting the analysis.")
        else:
            with st.spinner("Analyzing message and preparing explanations..."):
                st.session_state.analysis_result = analyze_email(email_text, num_features)
                st.session_state.analysis_error = None
    except Exception as exc:
        st.session_state.analysis_result = None
        st.session_state.analysis_error = str(exc)

if st.session_state.analysis_error:
    st.error(f"Analysis failed: {st.session_state.analysis_error}")


result = st.session_state.analysis_result

if result is None:
    section("02", "Your analysis")
    st.markdown(
        """
        <div class="empty-state">
          <div class="empty-icon">✳</div>
          <div class="empty-title">Your inbox deserves a second look.</div>
          <div class="empty-copy">Add an email above, then select Analyze email to see its classification and explanation.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    section("02", "Your analysis")

    phishing = result["prediction"] == 1
    phish_prob = result["phishing_probability"]
    legit_prob = result["legitimate_probability"]
    risk_percent = max(0, min(100, round(phish_prob * 100)))
    svm_pred = result["svm_prediction"]

    verdict_class = "verdict-danger" if phishing else "verdict-safe"
    verdict_title = "Phishing detected" if phishing else "Likely legitimate"
    verdict_copy = (
        "The Logistic Regression model classified this message as phishing. "
        "Be cautious with links, attachments, and requests for sensitive information."
        if phishing
        else "The Logistic Regression model classified this message as legitimate. "
        "Still verify the sender and destination links before taking action."
    )

    verdict_col, metric_col = st.columns([1.4, 0.8], gap="large")
    with verdict_col:
        st.markdown(
            f"""
            <div class="verdict {verdict_class}">
              <div class="verdict-overline">Primary classification · Logistic Regression</div>
              <div class="verdict-word">{verdict_title}</div>
              <div class="verdict-description">{verdict_copy}</div>
              <div class="probability-line">
                <div class="probability-fill" style="width:{risk_percent}%;background:{'#C2594B' if phishing else '#2E6F65'};"></div>
              </div>
              <div class="fine-print">Phishing probability: <b>{phish_prob:.2%}</b> &nbsp; · &nbsp; Legitimate probability: <b>{legit_prob:.2%}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with metric_col:
        if svm_pred is not None:
            agrees = svm_pred == result["prediction"]
            svm_verdict = "Phishing" if svm_pred == 1 else "Legitimate"
            st.markdown(
                f"""
                <div class="card-box">
                  <div class="card-label">Independent model check</div>
                  <div class="card-title" style="font-size:1.25rem;">{"Models agree" if agrees else "Models differ"}</div>
                  <span class="tag {"tag-risk" if not agrees else ""}">{"AGREEMENT" if agrees else "REVIEW ADVISED"}</span>
                  <div class="card-copy" style="margin-top:.85rem;margin-bottom:.25rem;">Linear SVM: <b>{svm_verdict}</b></div>
                  <div class="fine-print">Decision margin: {result["svm_score"]:+.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Linear SVM artifact not found.")

    st.markdown(
        '<div class="fine-print" style="margin-top:.4rem;">Probabilities are model estimates, not guarantees of safety. The SVM decision margin is not a probability.</div>',
        unsafe_allow_html=True,
    )

    section("03", "Understand the signals")
    tactics_col, lime_col = st.columns([0.9, 1.1], gap="large")

    with tactics_col:
        if result["tactic_columns"] is None:
            st.info("Tactics classifier artifact was not found.")
        else:
            tags_html = (
                "".join(
                    f'<span class="tag tag-risk">{html.escape(tactic)}</span>'
                    for tactic in result["active_tactics"]
                )
                if result["active_tactics"]
                else '<div class="card-copy" style="margin:.5rem 0;">No tactic crossed the 0.50 threshold.</div>'
            )
            bars_html = "".join(
                f"""
                <div class="tactic-head">
                  <strong>{html.escape(TACTIC_LABELS.get(col, col))}</strong>
                  <span>{max(0.0, min(1.0, float(prob))):.1%} · {"Active" if int(flag) == 1 else "Below 0.50"}</span>
                </div>
                <div class="bar-track"><div class="bar-fill" style="width:{max(0.0, min(1.0, float(prob))) * 100:.2f}%;"></div></div>
                """
                for col, flag, prob in zip(
                    result["tactic_columns"],
                    result["tactic_predictions"],
                    result["tactic_probabilities"],
                )
            )
            st.markdown(
                f"""
                <div class="card-box">
                  <div class="card-label">Behavioral patterns · Multi-label classifier</div>
                  <div class="card-title">Social engineering tactics</div>
                  {tags_html}
                  {bars_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with lime_col:
        terms = result["lime_terms"]
        max_weight = max((abs(float(weight)) for _, weight in terms), default=0.001) or 0.001
        lime_html = "".join(
            f"""
            <div class="lime-row">
              <div class="lime-term">{html.escape(str(term))}</div>
              <div class="lime-track"><div class="{"lime-pos" if float(weight) >= 0 else "lime-neg"}" style="width:{min(100.0, abs(float(weight)) / max_weight * 100):.2f}%;"></div></div>
              <div class="lime-value">{float(weight):+.4f}</div>
            </div>
            """
            for term, weight in terms
        )
        st.markdown(
            f"""
            <div class="card-box">
              <div class="card-label">Local model explanation · LIME</div>
              <div class="card-title">Which words mattered?</div>
              <div class="card-copy">Positive weights push the local explanation toward Phishing; negative weights push toward Legitimate.</div>
              {lime_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    section("04", "Inspection details")
    details_col, email_col = st.columns([1, 1], gap="large")
    with details_col:
        lr_text = "Phishing" if result["prediction"] == 1 else "Legitimate"
        svm_text = (
            f"Phishing (margin {result['svm_score']:+.4f})"
            if svm_pred == 1
            else (f"Legitimate (margin {result['svm_score']:+.4f})" if svm_pred is not None else "Unavailable")
        )
        st.markdown(
            f"""
            <div class="card-box">
              <div class="card-label">Classifier outputs & benchmark context</div>
              <div style="font-weight:700;margin-bottom:.4rem;">Current message predictions</div>
              <div class="card-copy" style="margin-bottom:.2rem;">Logistic Regression: <b>{lr_text}</b> ({phish_prob:.2%})</div>
              <div class="card-copy" style="margin-bottom:0;">Linear SVM: <b>{svm_text}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Benchmark summary & scope notes"):
            st.write("Corpus size: 163,942 cleaned English emails across 7 sources.")
            st.write("Random 80/20 split: Logistic Regression 98.84% accuracy; Linear SVM 99.58% accuracy.")
            st.write("Held-out Nazario phishing recall: ~84.73% (reflects domain shift).")
            st.write("Tactics subset (n = 200): 0.7723 Macro F1 across 5 tactics.")
            st.write("Scope: Text-only academic prototype; no link/attachment inspection; LIME weights are not standalone proof of a tactic.")
    with email_col:
        with st.expander("View analyzed email"):
            st.text(result["email"])

st.markdown(
    """
    <div class="footer">
      <span>PhishGuard AI · Email intelligence</span>
      <span>Academic NLP prototype · Decision support, not a safety guarantee</span>
    </div>
    """,
    unsafe_allow_html=True,
)