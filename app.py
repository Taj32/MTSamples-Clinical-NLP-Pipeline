# app.py — Hugging Face Spaces entry point
import os
import sys
import torch
import streamlit as st
from pathlib import Path

from src.api.inference import ROUTING_THRESHOLD

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical NLP Pipeline",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Model download on first run ───────────────────────────────────────────────
HF_USERNAME  = "Hipps"   # replace with your HF username
STAGE1_REPO  = f"{HF_USERNAME}/clinical-nlp-mtsamples-stage1"
STAGE2_REPO  = f"{HF_USERNAME}/clinical-nlp-mtsamples-stage2"
MODELS_DIR   = Path("models")
STAGE1_PATH  = MODELS_DIR / "stage1_best.pt"
STAGE2_PATH  = MODELS_DIR / "stage2_best.pt"

@st.cache_resource(show_spinner="Downloading models from HuggingFace Hub...")
def download_models():
    from huggingface_hub import hf_hub_download
    MODELS_DIR.mkdir(exist_ok=True)
    if not STAGE1_PATH.exists():
        st.info("Downloading Stage 1 model (~400MB)...")
        hf_hub_download(
            repo_id=STAGE1_REPO, filename="model.pt",
            local_dir=str(MODELS_DIR), local_dir_use_symlinks=False,
        )
        (MODELS_DIR / "model.pt").rename(STAGE1_PATH)
    if not STAGE2_PATH.exists():
        st.info("Downloading Stage 2 model (~400MB)...")
        hf_hub_download(
            repo_id=STAGE2_REPO, filename="model.pt",
            local_dir=str(MODELS_DIR), local_dir_use_symlinks=False,
        )
        (MODELS_DIR / "model.pt").rename(STAGE2_PATH)
    return str(STAGE1_PATH), str(STAGE2_PATH)


@st.cache_resource(show_spinner="Loading models into memory (this takes ~60 seconds on first load)...")
def load_all_models():
    s1_path, s2_path = download_models()
    from src.explainability.shap_explainer import load_model_from_checkpoint
    from src.ner.entity_extractor import load_ner_models
    from src.preprocessing.medspacy_pipeline import build_medspacy_pipeline

    s1_model, s1_tok, s1_l2i, s1_i2l = load_model_from_checkpoint(s1_path, stage=1)
    s2_model, s2_tok, s2_l2i, s2_i2l = load_model_from_checkpoint(s2_path, stage=2)
    nlp_sci, nlp_bc5 = load_ner_models()
    medspacy_nlp = build_medspacy_pipeline()

    return {
        "s1_model": s1_model, "s1_tok": s1_tok,
        "s1_l2i": s1_l2i,     "s1_i2l": s1_i2l,
        "s2_model": s2_model, "s2_tok": s2_tok,
        "s2_l2i": s2_l2i,     "s2_i2l": s2_i2l,
        "nlp_sci": nlp_sci,   "nlp_bc5": nlp_bc5,
        "medspacy_nlp": medspacy_nlp,
    }


# ── Sample reports ────────────────────────────────────────────────────────────
SAMPLES = {
    "Cardiovascular (specialty report)": """Patient is a 58-year-old male with a 3-day history of chest pain and shortness of breath. Past medical history significant for congestive heart failure and hypertension. Current medications include furosemide 40mg daily and lisinopril 10mg daily. On examination, blood pressure 158/94, heart rate 102, bilateral pulmonary crackles noted. EKG demonstrates left bundle branch block. Echocardiogram ordered. Impression: Acute decompensated heart failure. Cardiology consultation requested, patient admitted for IV diuresis.""",


    "Orthopedic (specialty report)": """Patient is a 45-year-old female with right knee pain for 6 months. History of osteoarthritis. MRI shows medial meniscus tear and chondromalacia patella.
PHYSICAL EXAMINATION: Right knee swelling with restricted range of motion. McMurray test positive.
ASSESSMENT: Right medial meniscus tear with underlying osteoarthritis.
PLAN: Arthroscopic partial meniscectomy recommended. Physical therapy for quadriceps strengthening.""",

    "Surgical procedure note": """PREOPERATIVE DIAGNOSIS: Acute appendicitis.
POSTOPERATIVE DIAGNOSIS: Acute appendicitis, confirmed.
PROCEDURE PERFORMED: Laparoscopic appendectomy.
ANESTHESIA: General endotracheal.
ESTIMATED BLOOD LOSS: Minimal.
PROCEDURE: Patient was prepped and draped in the usual sterile fashion. Three trocar sites were placed. The appendix was identified, dissected free, and removed via endoscopic bag.""",

    "Psychiatric (specialty report)": """Patient is a 32-year-old female presenting for medication management of major depressive disorder. Currently on sertraline 100mg daily. Reports improved mood but ongoing insomnia and anhedonia. Denies suicidal ideation.
MENTAL STATUS: Alert and oriented. Affect flat but reactive. Thought process linear.
ASSESSMENT: Major depressive disorder, moderate severity, partial response to sertraline.
PLAN: Increase sertraline to 150mg. Add mirtazapine 15mg QHS for insomnia. Follow up in 4 weeks.""",
}


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🏥 Clinical NLP Pipeline")
st.markdown(
    "**Two-stage hierarchical clinical document classifier** — "
    "Stage 1 identifies document type, Stage 2 classifies clinical specialty. "
    "Includes NER, ICD-10 mapping, and SHAP explanations."
)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    **Project 2** of the Healthcar AI Summer Portfolio
    *Tajvir S. Chahal | Summer 2026*

    **Models:**
    - Bio_ClinicalBERT (chunk-and-pool)
    - Stage 1: 5 document types (F1: 0.528)
    - Stage 2: 11 specialties (F1: 0.662)

    **Pipeline:**
    - medspaCy preprocessing
    - scispaCy + BC5CDR NER
    - ICD-10 lookup mapping
    - SHAP explainability (local only)

    **Stack:** PyTorch · HuggingFace · FastAPI  
    Docker · MLflow · Streamlit
    """)

    st.markdown("---")
    st.markdown("**Sample Reports**")
    sample_choice = st.selectbox(
        "Load a sample:", ["(paste your own)"] + list(SAMPLES.keys())
    )

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input Report")
    if sample_choice != "(paste your own)":
        report_text = st.text_area(
            "Clinical report text:", value=SAMPLES[sample_choice], height=300
        )
    else:
        report_text = st.text_area(
            "Paste a clinical report here:", height=300,
            placeholder="SUBJECTIVE: Patient presents with..."
        )

    include_shap = st.checkbox(
        "Include SHAP explanation (slower, ~60s)", value=False
    )
    run_button = st.button("🔍 Analyse Report", type="primary", use_container_width=True)

with col2:
    st.subheader("Results")

    if run_button and report_text.strip():
        if len(report_text.strip()) < 20:
            st.error("Report too short — please enter at least 20 characters.")
        else:
            try:
                models = load_all_models()

                with st.spinner("Running pipeline..."):
                    from src.api.inference import (
                        run_stage1, run_stage2, run_ner_pipeline
                    )
                    import time
                    t0 = time.time()
                    s1_result  = run_stage1(report_text, models)
                    ner_result = run_ner_pipeline(report_text, models)
                    s1_label = s1_result["predicted_label"]
                    s1_conf  = s1_result["confidence"]
                    routed   = (s1_label == "specialty_report") or (s1_conf < ROUTING_THRESHOLD)

                    s2_result = None
                    if routed:
                        s2_result = run_stage2(
                            report_text, models,
                            include_shap=include_shap
                        )
                    elapsed = round((time.time() - t0) * 1000)

                # ── Stage 1 result ──────────────────────────────────────────
                st.markdown("#### Stage 1 — Document Type")
                label_colors = {
                    "specialty_report":  "🟢",
                    "procedure_note":    "🔵",
                    "consultation":      "🟡",
                    "discharge_summary": "🟠",
                    "progress_note":     "🟣",
                }
                emoji = label_colors.get(s1_label, "⚪")
                st.metric(
                    f"{emoji} Document Type",
                    s1_label.replace("_", " ").title(),
                    f"{s1_result['confidence']:.1%} confidence"
                )

                if routed:
                    if s1_label == "specialty_report":
                        st.success("✅ Routed to Stage 2 — specialty_report detected")
                    elif s1_conf < ROUTING_THRESHOLD:
                        st.warning(
                            f"⚠️ Stage 1 low confidence ({s1_conf:.1%}) — "
                            f"routing to Stage 2 via confidence threshold"
                        )
                else:
                    if s1_conf < ROUTING_THRESHOLD and s1_label != "specialty_report":
                        st.warning(
                            f"⚠️ Stage 1 low confidence ({s1_conf:.1%}) — "
                            f"routing to Stage 2 anyway (predicted: {s1_label})"
                        )
                    else:
                        st.info(f"ℹ️ Stopped at Stage 1 — document type: **{s1_label}**")

                if s1_result.get("warning_message"):
                    st.warning(s1_result["warning_message"])

                # ── Stage 2 result ──────────────────────────────────────────
                if s2_result:
                    st.markdown("#### Stage 2 — Clinical Specialty")
                    st.metric(
                        "🏥 Specialty",
                        s2_result["predicted_label"].replace("_", " ").title(),
                        f"{s2_result['confidence']:.1%} confidence"
                    )

                    with st.expander("All specialty scores"):
                        scores = s2_result["all_scores"]
                        sorted_scores = sorted(
                            scores.items(), key=lambda x: x[1], reverse=True
                        )
                        for label, score in sorted_scores:
                            st.progress(
                                score,
                                text=f"{label.replace('_',' ').title()}: {score:.1%}"
                            )

                # ── NER / ICD-10 ────────────────────────────────────────────
                st.markdown("#### Extracted Entities & ICD-10 Codes")

                if ner_result["icd10_codes"]:
                    icd_data = [
                        {
                            "Entity": e["entity"],
                            "ICD-10": e["code"],
                            "Description": e["description"],
                            "Match": e["match_type"],
                        }
                        for e in ner_result["icd10_codes"]
                    ]
                    st.dataframe(icd_data, use_container_width=True)
                else:
                    st.caption("No ICD-10 codes matched for this report.")

                with st.expander(
                    f"All entities ({ner_result['entity_count']['total']} found, "
                    f"{ner_result['entity_count']['positive']} positive)"
                ):
                    for ent in ner_result["entities"]:
                        flags = []
                        if ent["negated"]:    flags.append("❌ negated")
                        if ent["uncertain"]:  flags.append("⚠️ uncertain")
                        if ent["family"]:     flags.append("👨‍👩‍👧 family")
                        flag_str = "  ".join(flags) if flags else "✅ positive"
                        st.markdown(
                            f"**{ent['text']}** `{ent['label']}` "
                            f"({ent['source']}) — {flag_str}"
                        )

                with st.expander("Sections detected"):
                    st.write(ner_result["sections"])

                # ── SHAP explanation ────────────────────────────────────────
                if include_shap and s2_result and "shap_html" in s2_result:
                    st.markdown("#### SHAP Token Explanation")
                    if s2_result.get("shap_html"):
                        st.components.v1.html(
                            s2_result["shap_html"], height=400, scrolling=True
                        )
                    elif s2_result.get("shap_explanation", {}).get("shap_unavailable"):
                        st.warning(
                            "SHAP not available in this deployment environment. "
                            "Run locally with GPU for SHAP explanations."
                        )

                st.caption(f"⏱ Total pipeline time: {elapsed}ms")

            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.exception(e)

    elif run_button:
        st.warning("Please enter a report first.")
    else:
        st.info("👈 Paste a clinical report or select a sample, then click Analyse.")