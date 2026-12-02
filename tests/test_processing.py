import pytest


def test_medspacy_pipeline_loads():
    from src.preprocessing.medspacy_pipeline import build_medspacy_pipeline
    nlp = build_medspacy_pipeline()
    assert nlp is not None


def test_preprocess_basic_report():
    from src.preprocessing.medspacy_pipeline import (
        build_medspacy_pipeline,
        preprocess_report,
    )
    nlp = build_medspacy_pipeline()
    text = "Patient presents with chest pain. History of hypertension. Plan: EKG."
    result = preprocess_report(text, nlp)
    assert "expanded" in result
    assert "sections" in result
    assert isinstance(result["expanded"], str)
    assert len(result["expanded"]) > 0


def test_abbreviation_expansion():
    from src.preprocessing.medspacy_pipeline import (
        build_medspacy_pipeline,
        preprocess_report,
    )
    nlp = build_medspacy_pipeline()
    text = "Pt c/o SOB and CP. Hx of HTN. f/u in 2 weeks."
    result = preprocess_report(text, nlp)
    # Expanded text should be longer than original
    assert len(result["expanded"]) >= len(text)


def test_section_detection():
    from src.preprocessing.medspacy_pipeline import (
        build_medspacy_pipeline,
        preprocess_report,
    )
    nlp = build_medspacy_pipeline()
    text = """ASSESSMENT: Acute MI.
    PLAN: Admit to CCU, cardiology consult."""
    result = preprocess_report(text, nlp)
    sections = result["sections"]
    assert isinstance(sections, dict)