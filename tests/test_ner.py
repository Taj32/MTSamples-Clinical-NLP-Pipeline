# tests/test_ner.py
import pytest


@pytest.fixture(scope="module")
def ner_models():
    from src.ner.entity_extractor import load_ner_models
    return load_ner_models()


@pytest.fixture(scope="module")
def medspacy_nlp():
    from src.preprocessing.medspacy_pipeline import build_medspacy_pipeline
    return build_medspacy_pipeline()


def test_ner_models_load(ner_models):
    nlp_sci, nlp_bc5 = ner_models
    assert nlp_sci is not None
    assert nlp_bc5 is not None


def test_entity_extraction(ner_models, medspacy_nlp):
    from src.ner.entity_extractor import extract_entities
    nlp_sci, nlp_bc5 = ner_models
    text = "Patient has chest pain and hypertension. Taking lisinopril daily."
    entities = extract_entities(text, nlp_sci, nlp_bc5, medspacy_nlp)
    assert isinstance(entities, list)
    assert len(entities) > 0
    # Each entity should have required fields
    for ent in entities:
        assert "text" in ent
        assert "label" in ent
        assert "negated" in ent


def test_negation_detection(ner_models, medspacy_nlp):
    from src.ner.entity_extractor import extract_entities, get_positive_entities
    nlp_sci, nlp_bc5 = ner_models
    text = "Patient denies chest pain. No shortness of breath reported."
    entities = extract_entities(text, nlp_sci, nlp_bc5, medspacy_nlp)
    positive = get_positive_entities(entities)
    # Negated entities should be filtered out
    negated_texts = [e["text"].lower() for e in entities if e["negated"]]
    positive_texts = [e["text"].lower() for e in positive]
    for neg in negated_texts:
        assert neg not in positive_texts


def test_icd10_mapping():
    from src.ner.icd10_mapper import build_report_json
    entities = [
        {"text": "chest pain", "label": "DISEASE", "source": "bc5cdr",
         "negated": False, "uncertain": False, "family": False},
        {"text": "hypertension", "label": "DISEASE", "source": "bc5cdr",
         "negated": False, "uncertain": False, "family": False},
    ]
    result = build_report_json(
        report_index=0, specialty="cardiovascular",
        original_text="chest pain and hypertension", entities=entities, sections={}
    )
    assert "icd10_codes" in result
    assert "entities" in result
    # chest pain should map to a code
    codes = [c["entity"] for c in result["icd10_codes"]]
    assert any("chest pain" in c.lower() for c in codes)