---
title: Clinical NLP Pipeline
emoji: ⚕️
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.58.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Clinical NLP Pipeline — MTSamples Medical Specialty Classification

Two-stage hierarchical clinical document classifier built on Bio_ClinicalBERT.

**Stage 1** classifies document type (procedure note, consultation, discharge summary, progress note, specialty report).  
**Stage 2** classifies clinical specialty (cardiovascular, orthopedic, neurology, gastroenterology, and 7 more).

Includes medspaCy NER, ICD-10 mapping, and SHAP explainability.

Built by Tajvir Chahal as Portfolio Project - Summer 2026.