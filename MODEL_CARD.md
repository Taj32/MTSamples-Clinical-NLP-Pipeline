# Model Card — MTSamples Clinical NLP Pipeline

**Author:** Tajvir S. Chahal  
**Date:** July 2026  
**Project:** Healthcare AI Playbook — Summer 2026, Project 2  
**Live Demo:** https://huggingface.co/spaces/Hipps/clinical-nlp-pipeline  
**GitHub:** https://github.com/Taj32/MTSamples-Clinical-NLP-Pipeline

---

## Model Overview

This repository contains two fine-tuned Bio_ClinicalBERT classifiers operating as a
hierarchical two-stage pipeline for clinical document classification.

| | Stage 1 | Stage 2 |
|---|---|---|
| **Task** | Document type classification | Clinical specialty classification |
| **Classes** | 5 | 11 |
| **Base model** | emilyalsentzer/Bio_ClinicalBERT | emilyalsentzer/Bio_ClinicalBERT |
| **Architecture** | Chunk-and-pool + FocalLoss | Chunk-and-pool + CrossEntropy |
| **Test Macro F1** | 0.528 | 0.662 |
| **TF-IDF Baseline** | 0.494 | 0.605 |
| **Training data** | MTSamples (3,476 train samples) | MTSamples (2,073 train samples) |

---

## Dataset

**MTSamples** (https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)  
- License: CC0 Public Domain  
- 4,999 transcribed medical reports across 40 specialties  
- 33 null transcriptions dropped → 4,966 clean rows  
- No data use agreement required

**Important limitation:** MTSamples consists of transcribed dictation samples, not
full EHR notes. Real clinical notes differ in structure, abbreviation density, and
completeness. Models trained on MTSamples may not generalise directly to production
EHR data without fine-tuning.

---

## Stage 1 — Document Type Classifier

### Label Consolidation
Six format-based raw labels consolidated to five classes:

| Class | Description | Train N |
|-------|-------------|---------|
| specialty_report | Clinical specialty consultation or assessment | 2,073 |
| procedure_note | Surgical or procedural operative report | 1,148 |
| consultation | Referral consultation note | 539 |
| progress_note | SOAP or progress note | 308 |
| discharge_summary | Hospital discharge summary | 108 |

### Training Configuration
- Base model: `emilyalsentzer/Bio_ClinicalBERT`
- Chunking: 512-token chunks, 256-token stride, max 4 chunks, mean-pool [CLS]
- Loss: FocalLoss (γ=2.0) with inverse-frequency class weights
- Optimizer: AdamW, lr=2e-5, warmup_ratio=0.15
- Epochs: 5 (best checkpoint at epoch 2, val F1=0.4285)
- Batch size: 8

### Performance vs Baseline

| Metric | TF-IDF + LR | ClinicalBERT |
|--------|------------|--------------|
| Test Macro F1 | 0.494 | **0.528** |
| Test Accuracy | — | 0.474 |

### Per-Class Results

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| consultation | 0.38 | 0.74 | 0.50 | 77 |
| discharge_summary | 0.67 | 1.00 | 0.80 | 16 |
| procedure_note | 0.43 | 0.98 | 0.60 | 163 |
| progress_note | 0.29 | 0.66 | 0.41 | 44 |
| specialty_report | 0.90 | 0.20 | 0.33 | 445 |

### Known Limitations — Stage 1
- **specialty_report recall = 0.20** — the model misclassifies most specialty reports
  as procedure_note or progress_note due to vocabulary overlap. A cardiology specialty
  report and a cardiology operative note share nearly identical clinical terminology;
  the distinguishing signal is structural/format-level, not content-level.
- **Mitigation:** A confidence threshold (0.65) routes low-confidence Stage 1
  predictions to Stage 2 regardless of predicted label, partially compensating for
  low recall on specialty_report.
- **Root cause:** ~180 training examples per class on average — below the ~500
  typically needed for reliable BERT fine-tuning. Further gains would require more
  labeled data or a long-document transformer (Longformer/BigBird) to better capture
  document-level structural signals.
- Eight training configurations tested (cross-entropy, focal loss, class weight
  overrides, structural features): performance ceiling consistently 0.51–0.53.

---

## Stage 2 — Clinical Specialty Classifier

### Label Consolidation
34 raw specialty labels consolidated to 11 classes:

| Class | Included Specialties | Train N |
|-------|---------------------|---------|
| cardiovascular_pulmonary | Cardiovascular/Pulmonary | 306 |
| orthopedic | Orthopedic | 276 |
| general_other | General Medicine, Allergy/Immunology, Autopsy, Chemo, Cosmetic, Dentistry, Diets, Discharge, Letters, Office Notes | 480 |
| neurology | Neurology, Neurosurgery | 209 |
| gastroenterology | Gastroenterology | 178 |
| urology_nephrology | Urology, Nephrology | 175 |
| ent_ophthalmology | ENT, Ophthalmology | 149 |
| radiology | Radiology | 195 |
| obgyn | OB/GYN | 111 |
| psychiatry | Psychiatry/Psychology | 53 |
| oncology | Hematology/Oncology | 61 |

### Training Configuration
- Base model: `emilyalsentzer/Bio_ClinicalBERT`
- Chunking: 512-token chunks, 256-token stride, max 4 chunks, mean-pool [CLS]
- Loss: CrossEntropyLoss with inverse-frequency class weights
- Optimizer: AdamW, lr=2e-5, warmup_ratio=0.15, dropout=0.1
- Epochs: 4 (best checkpoint at epoch 3, val F1=0.6359)
- Batch size: 8

### Performance vs Baseline

| Metric | TF-IDF + LR | ClinicalBERT |
|--------|------------|--------------|
| Test Macro F1 | 0.605 | **0.662** |
| Test Accuracy | — | 0.625 |

### Per-Class Results

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| cardiovascular_pulmonary | 0.68 | 0.64 | 0.66 | 56 |
| ent_ophthalmology | 0.77 | 0.89 | 0.83 | 27 |
| gastroenterology | 0.76 | 0.74 | 0.75 | 34 |
| general_other | 0.68 | 0.53 | 0.59 | 99 |
| neurology | 0.47 | 0.77 | 0.59 | 48 |
| obgyn | 0.63 | 0.74 | 0.68 | 23 |
| oncology | 0.39 | 0.54 | 0.45 | 13 |
| orthopedic | 0.82 | 0.53 | 0.65 | 60 |
| psychiatry | 1.00 | 0.62 | 0.77 | 8 |
| radiology | 0.30 | 0.29 | 0.30 | 41 |
| urology_nephrology | 0.69 | 0.86 | 0.77 | 36 |

### Known Limitations — Stage 2
- **Radiology F1 = 0.30** — radiology reports use generic anatomical and procedural
  vocabulary that overlaps heavily with other specialties. The model cannot reliably
  distinguish "chest X-ray shows consolidation" from a pulmonary report.
- **Oncology F1 = 0.45** — small support (13 test samples) and vocabulary overlap
  with other specialties.
- **Three training runs** with varying hyperparameters confirmed a performance ceiling
  around 0.64–0.66, consistent with ~180 training examples per class.
- **Longformer/BigBird** would likely improve performance — 61.3% of Stage 2 reports
  exceed 512 tokens and are truncated to 4 chunks. A long-document transformer could
  process the full context.

---

## NER Pipeline

### Models Used
- `en_core_sci_md` (scispaCy) — general biomedical entity extraction
- `en_ner_bc5cdr_md` (BC5CDR) — disease and chemical/drug extraction
- medspaCy ConText — negation, uncertainty, and family-history detection
- PyRuSH sentence segmentation tuned for clinical text

### ICD-10 Mapping
- Curated lookup table of ~70 common conditions
- Three match strategies: exact → substring → partial
- **UMLS EntityLinker deferred** — full UMLS linking requires a 9GB download and
  institutional access. The lookup table approximates this for the most common
  conditions. Production systems should use the full UMLS EntityLinker.

### Known Limitations — NER
- BC5CDR classifies clinical abbreviations (e.g. QHS, PRN) as CHEMICAL — these are
  dosing instructions, not chemicals. A post-processing filter would remove common
  abbreviations from the chemical entity set.
- UMLS EntityLinker not used — ICD-10 coverage limited to ~70 conditions in the
  lookup table.
- scispaCy version pinned to 0.5.4 with spaCy 3.7.5 due to environment compatibility
  constraints (medspaCy 1.3.1 requires spaCy ≥3.8 on Python 3.12, creating an
  irreconcilable conflict with scispaCy model requirements).

---

## Explainability

- **SHAP** (SHapley Additive exPlanations) implemented for Stage 2 predictions
- Token-level importance rendered as color-coded HTML overlay (green = supports,
  red = opposes prediction)
- Truncated to 200 tokens for computational efficiency (~60 seconds on GPU)
- **SHAP unavailable in Docker/HF Spaces deployment** — numpy version conflict
  between shap (requires ≥2.0) and scispaCy/thinc (require <2.0). SHAP runs
  correctly in the local GPU environment. Production fix: separate NER and
  explainability into independent microservices with isolated dependencies.

---

## Deployment

| Environment | Inference | SHAP | NER | Speed |
|-------------|-----------|------|-----|-------|
| Local (RTX 4070 Ti Super) | GPU | ✅ | ✅ | ~200ms |
| Docker (CPU) | CPU | ❌ | ✅ | ~300ms |
| HF Spaces (CPU) | CPU | ❌ | ✅ | ~1500ms |

- Docker image: explicit ordered installs required due to spaCy/medspaCy/numpy
  version triangle
- HF Spaces: Python 3.10 pinned via `.python-version` (Python 3.13 default has no
  pre-built blis wheels)
- Cold start on HF Spaces: ~90 seconds (model download ~800MB + pipeline load)

---

## Ethical Considerations

- **Not for clinical use** — this system is a portfolio demonstration and has not
  been validated for clinical decision support.
- **MTSamples bias** — training data consists of transcribed dictation samples from
  an unknown distribution of providers and institutions. Demographic information
  (patient age, sex, race) was not used in training but may be correlated with
  specialty labels.
- **Label noise** — MTSamples specialty labels are provider-assigned and may be
  inconsistent. Some reports are ambiguously labeled (e.g. a cardiovascular procedure
  note labeled as Surgery).
- **Class imbalance** — Surgery constitutes ~22% of MTSamples. Underrepresented
  specialties (psychiatry N=53, oncology N=61) have substantially lower performance.

---

## FDA SaMD Relevance

A deployed version of this system used to assist clinical decisions would fall under
FDA's Software as a Medical Device (SaMD) framework. It would likely require a 510(k)
or De Novo submission with evidence of clinical safety and effectiveness. The
MODEL_CARD.md stratified performance metrics and per-class analysis directly mirror
the evidence package required in a regulatory submission. Demographic-stratified
performance analysis (not available for MTSamples due to missing demographic data)
would be required for a real submission.

---

## Citation

```
@misc{chahal2026clinicalnlp,
  author = {Chahal, Tajvir S.},
  title = {MTSamples Clinical NLP Pipeline: Two-Stage Hierarchical
           Clinical Document Classification},
  year = {2026},
  url = {https://github.com/[your-github-username]/MTSamples-Clinical-NLP-Pipeline}
}
```