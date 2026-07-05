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

# MTSamples Clinical NLP Pipeline

![CI](https://github.com/taj32/MTSamples-Clinical-NLP-Pipeline/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red)
![spaCy](https://img.shields.io/badge/spaCy-3.7.5-09a3d5)
![License](https://img.shields.io/badge/license-MIT-green)

**Live Demo:** https://huggingface.co/spaces/Hipps/clinical-nlp-pipeline

A production-grade two-stage hierarchical clinical document classification system built on Bio_ClinicalBERT. Classifies medical transcription reports by document type and clinical specialty, with NER, ICD-10 mapping, and SHAP explainability.

Built as Project 2 of the Healthcare AI Playbook — Summer 2026.

---

## Architecture

```mermaid
flowchart TD
    A[Raw Clinical Report] --> B[medspaCy Preprocessing]
    B --> C[Abbreviation Expansion\nSection Parsing\nConText Negation]
    C --> D[Stage 1: Document Type Classifier\nBio_ClinicalBERT chunk-and-pool\nFocalLoss · 5 classes]
    D -->|specialty_report OR\nconfidence < 0.65| E[Stage 2: Specialty Classifier\nBio_ClinicalBERT chunk-and-pool\nCrossEntropy · 11 classes]
    D -->|procedure_note\ndischarge_summary\nconsultation\nprogress_note| F[Stop — Document Type Label]
    E --> G[Specialty Label + Confidence]
    C --> H[NER Pipeline\nscispaCy en_core_sci_md\nBC5CDR en_ner_bc5cdr_md]
    H --> I[Entity Extraction\nNegation Filtering\nDeduplication]
    I --> J[ICD-10 Mapping\n~70 condition lookup]
    G --> K[Final Output]
    J --> K
    K --> L[FastAPI Response\nStreamlit Dashboard]
```

---

## Results

### Stage 1 — Document Type (5 classes)

| Model | Test Macro F1 |
|-------|--------------|
| TF-IDF + Logistic Regression | 0.494 |
| Bio_ClinicalBERT + FocalLoss | **0.528** |

### Stage 2 — Clinical Specialty (11 classes)

| Model | Test Macro F1 |
|-------|--------------|
| TF-IDF + Logistic Regression | 0.605 |
| Bio_ClinicalBERT chunk-and-pool | **0.662** |

Strong per-class results: ENT/Ophthalmology (0.83), Psychiatry (0.77), Urology/Nephrology (0.77), Gastroenterology (0.75). Radiology remains the weakest class (0.30) due to vocabulary overlap with other specialties.

---

## Quick Start

### Option 1 — Docker (recommended)

```bash
git clone https://github.com/taj32/MTSamples-Clinical-NLP-Pipeline
cd MTSamples-Clinical-NLP-Pipeline
docker-compose up --build
```

API available at `http://localhost:8000`  
MLflow UI at `http://localhost:5000`  
Interactive docs at `http://localhost:8000/docs`

### Option 2 — Local (GPU)

```bash
git clone https://github.com/taj32/MTSamples-Clinical-NLP-Pipeline
cd MTSamples-Clinical-NLP-Pipeline
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install spacy==3.7.5
pip install medspacy --no-deps && pip install pysbd medspacy-quickumls PyRuSH==1.0.13
pip install scispacy==0.5.4 --no-deps && pip install nmslib-metabrainz pysimstring
pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| GET | `/metrics` | Model performance metrics |
| POST | `/predict/doctype` | Stage 1 document type classification |
| POST | `/predict/specialty` | Two-stage classification with SHAP |
| POST | `/predict/full` | Full pipeline: NER + ICD-10 + both stages + SHAP |

Example request:

```bash
curl -X POST http://localhost:8000/predict/full \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient presents with chest pain and shortness of breath. History of congestive heart failure. Assessment: acute decompensated heart failure. Plan: IV diuresis, cardiology consult.", "include_shap": false}'
```

---

## Project Structure
MTSamples-Clinical-NLP-Pipeline/
├── src/
│   ├── preprocessing/          # medspaCy pipeline, abbreviation expansion
│   ├── ner/                    # scispaCy NER, ICD-10 mapping
│   ├── stage1_doctype/         # label consolidation, structural features
│   ├── stage2_specialty/       # TF-IDF baseline
│   ├── model/                  # ChunkPoolClinicalBERT, FocalLoss, trainer
│   ├── explainability/         # SHAP explainer, HTML overlay
│   └── api/                    # FastAPI endpoints, inference registry
├── models/                     # Trained checkpoints (.pt files)
├── data/processed/             # Cleaned MTSamples splits
├── tests/                      # pytest test suite (19 tests)
├── outputs/explanations/       # SHAP HTML overlays, JSON artifacts
├── app.py                      # Streamlit dashboard (HF Spaces entry point)
├── Dockerfile                  # Production Docker image
├── docker-compose.yml          # API + MLflow services
├── MODEL_CARD.md               # Full model documentation
└── .github/workflows/ci.yml    # GitHub Actions CI

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Base model | Bio_ClinicalBERT (emilyalsentzer) |
| Framework | PyTorch + HuggingFace Transformers |
| Clinical NLP | medspaCy, scispaCy, BC5CDR |
| Experiment tracking | MLflow |
| Explainability | SHAP (local GPU only) |
| API | FastAPI + Uvicorn |
| Containerization | Docker + docker-compose |
| Dashboard | Streamlit |
| Deployment | Hugging Face Spaces (CPU) |
| CI/CD | GitHub Actions + ruff + pytest |

---

## Known Limitations

- **Stage 1 specialty_report recall = 0.20** — vocabulary overlap between specialty reports and procedure/progress notes. Mitigated by confidence threshold routing (< 0.65 → Stage 2).
- **Radiology F1 = 0.30** — generic anatomical vocabulary overlaps with all specialties.
- **SHAP unavailable in Docker/HF Spaces** — numpy version conflict between shap (≥2.0) and scispaCy (<2.0). Works locally with GPU.
- **MTSamples bias** — transcribed dictation samples, not full EHR notes. May not generalise to production clinical text without fine-tuning.
- **UMLS EntityLinker deferred** — ICD-10 mapping uses a curated ~70-condition lookup table rather than full UMLS.

See [MODEL_CARD.md](MODEL_CARD.md) for full documentation.

---

## Key Interview Talking Points

**Why two-stage?** Stage 1 separates document format from clinical content — a cardiology procedure note and a cardiology specialty report share vocabulary but serve different purposes. Routing by document type first reduces the specialty classification search space.

**Why ClinicalBERT over vanilla BERT?** Pre-trained on MIMIC-III clinical notes, so it understands clinical abbreviations, medication names, and diagnostic terminology that general BERT would treat as out-of-vocabulary.

**Why chunk-and-pool?** 63% of MTSamples reports exceed 512 tokens. Rather than truncating, we split into overlapping 512-token chunks and mean-pool the [CLS] embeddings, preserving full document context.

**Why FocalLoss for Stage 1?** Standard cross-entropy with class weights compensates for frequency imbalance but not for confidence imbalance. FocalLoss down-weights easy, confidently-correct predictions and focuses training on hard examples — directly addressing the model's tendency to over-predict `procedure_note`.

**FDA SaMD relevance?** A deployed version would fall under FDA's Software as a Medical Device framework, likely requiring 510(k) or De Novo submission. The MODEL_CARD.md stratified performance analysis mirrors a regulatory evidence package.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

*Dataset: MTSamples CC0 Public Domain*