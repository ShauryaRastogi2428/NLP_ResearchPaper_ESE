import json
from pathlib import Path

import streamlit as st
import pandas as pd
import torch

from why_inference import WhyPredictor

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Hinglish Abuse Detection | Explainable AI",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def load_predictor():
    # CPU inference is the most portable option on Streamlit Community Cloud.
    return WhyPredictor.load(str(BASE_DIR), device=torch.device("cpu"))

@st.cache_data
def load_report():
    path = BASE_DIR / "evaluation_results.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2rem;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px;
       background: linear-gradient(120deg,#24245d,#713b91); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#eee; margin:.5rem 0 0 0;}
.result {padding:1rem 1.2rem; border-radius:14px; border:1px solid #ddd;}
.small-note {font-size:.88rem; color:gray;}
</style>
<div class="hero">
<h1>🛡️ Hinglish Abuse Detection</h1>
<p>Explainable CNN–BiLSTM with Attention · Hindi + English + Hinglish comments</p>
</div>
""", unsafe_allow_html=True)

predictor = load_predictor()
st.caption("Enter a social-media comment to classify it and inspect the words that influenced the prediction.")

with st.form("analyze_form"):
    comment = st.text_area(
        "Enter a comment",
        placeholder="Example: Tum gande insaan ho...",
        height=130,
        max_chars=1000,
    )
    submitted = st.form_submit_button("Analyze comment", type="primary", use_container_width=True)

if submitted:
    if not comment.strip():
        st.warning("Please enter a comment first.")
    else:
        try:
            with st.spinner("Analyzing comment..."):
                result = predictor.analyze(comment.strip())

            abusive = result["label"] == 1
            col1, col2 = st.columns([1.2, 1])
            with col1:
                st.subheader("Prediction")
                if abusive:
                    st.error("ABUSIVE / AGGRESSIVE")
                else:
                    st.success("NON-AGGRESSIVE")
                st.metric("Model confidence", f'{result["confidence"]:.1%}')
                st.progress(float(result["confidence"]))
            with col2:
                st.subheader("Probability")
                st.metric("P(ABUSIVE / AGGRESSIVE)", f'{result["p_hate"]:.1%}')
                st.metric("Decision threshold", f"{predictor.threshold:.2f}")

            st.subheader("Why did the model predict this?")
            st.write(result["explanation"])

            evidence = result.get("evidence", [])
            if evidence:
                st.subheader("Important evidence words")
                ev_df = pd.DataFrame([
                    {"Word": x["token"], "Importance": round(x["importance"], 4),
                     "Attention": None if x["attention"] is None else round(x["attention"], 4)}
                    for x in evidence
                ])
                st.dataframe(ev_df, use_container_width=True, hide_index=True)
                st.bar_chart(ev_df.set_index("Word")[["Importance"]])
            else:
                st.info("No individual word crossed the model's evidence threshold.")

            with st.expander("Detected language-related cues"):
                c1, c2 = st.columns(2)
                c1.write("**Personal/insult cues**")
                c1.write(result.get("personal_abuse_terms") or result.get("insult_terms") or "None detected")
                c1.write("**Appearance-abuse cues**")
                c1.write(result.get("appearance_abuse_terms") or "None detected")
                c2.write("**Identity/community cues**")
                c2.write(result.get("identity_terms") or "None detected")
                c2.write("**Exclusion cues**")
                c2.write(result.get("exclusion_cues") or "None detected")

            if result.get("low_confidence"):
                st.warning("The model is less confident for this comment. Treat the result cautiously.")
            if result.get("truncated"):
                st.info("The comment was longer than the model's token limit; only the first 96 tokens were analyzed.")

            with st.expander("All analyzed tokens"):
                token_df = pd.DataFrame([
                    {"Token": x["token"], "Importance": round(x["importance"], 4),
                     "Attention": None if x["attention"] is None else round(x["attention"], 4)}
                    for x in result["tokens"]
                ])
                st.dataframe(token_df, use_container_width=True, hide_index=True)

            st.caption(result.get("disclaimer", "Predictions are model outputs and should not be treated as definitive judgments."))
        except Exception as exc:
            st.error(f"Could not analyze this comment: {exc}")

st.divider()
st.subheader("Model report")
report = load_report()
metrics = report.get("test_metrics", {})
if metrics:
    m1, m2, m3 = st.columns(3)
    m1.metric("Test accuracy", f'{metrics.get("Accuracy", 0):.2%}')
    m2.metric("Macro F1", f'{metrics.get("Macro-F1", 0):.2%}')
    m3.metric("ROC-AUC", f'{metrics.get("ROC-AUC", 0):.2%}')
    st.caption("Reported test-set metrics from the saved evaluation_results.json file.")
    if "test_accuracy_95ci" in report:
        lo, hi = report["test_accuracy_95ci"]
        st.caption(f"95% confidence interval for test accuracy: {lo:.2%}–{hi:.2%}")
else:
    st.info("Evaluation report not found.")

with st.expander("About this project"):
    st.write(
        "This application loads the saved custom CNN–BiLSTM + Attention model. "
        "It predicts NON-AGGRESSIVE or ABUSIVE / AGGRESSIVE and provides token-level "
        "occlusion evidence and cue-based explanation. It does not retrain the model."
    )
    st.warning(
        "Research prototype only. TRAC-1 is an aggression corpus; the output is not a "
        "legal, clinical, or definitive hate-speech judgment. Context, sarcasm, dialect, "
        "and annotation limitations can cause errors."
    )

st.caption("Built with Streamlit · PyTorch · Explainable NLP")
