# tests/test_api.py
"""
API endpoint tests using FastAPI's TestClient.
These tests mock model loading so no checkpoints are needed in CI.
"""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Mock prediction results so tests don't need actual model checkpoints
MOCK_S1_RESULT = {
    "predicted_label": "specialty_report",
    "confidence": 0.85,
    "all_scores": {"specialty_report": 0.85, "procedure_note": 0.10,
                   "consultation": 0.03, "progress_note": 0.01,
                   "discharge_summary": 0.01},
    "token_count": 80,
    "over_512_warning": False,
    "warning_message": None,
    "n_chunks_used": 1,
}

MOCK_S2_RESULT = {
    "predicted_label": "cardiovascular_pulmonary",
    "confidence": 0.89,
    "all_scores": {"cardiovascular_pulmonary": 0.89, "neurology": 0.05,
                   "general_other": 0.03, "orthopedic": 0.02, "radiology": 0.01},
    "token_count": 80,
    "over_512_warning": False,
    "warning_message": None,
    "n_chunks_used": 1,
}

MOCK_NER_RESULT = {
    "sections": ["preamble", "assessment", "plan"],
    "entities": [{"text": "chest pain", "label": "DISEASE", "source": "bc5cdr",
                  "negated": False, "uncertain": False, "family": False, "icd10": ""}],
    "icd10_codes": [{"code": "R07.9", "description": "Chest pain, unspecified",
                     "entity": "chest pain", "match_type": "exact"}],
    "entity_count": {"total": 1, "positive": 1, "icd_coded": 1},
}


@pytest.fixture(scope="module")
def client():
    with patch("src.api.inference.get_models") as mock_get_models, \
         patch("src.api.inference.run_stage1", return_value=MOCK_S1_RESULT), \
         patch("src.api.inference.run_stage2", return_value=MOCK_S2_RESULT), \
         patch("src.api.inference.run_ner_pipeline", return_value=MOCK_NER_RESULT):
        mock_get_models.return_value = {}
        from src.api.main import app
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "stage1" in data
    assert "stage2" in data
    assert data["stage1"]["test_macro_f1"] == 0.528
    assert data["stage2"]["test_macro_f1"] == 0.662


def test_predict_doctype_valid(client):
    with patch("src.api.inference.run_stage1", return_value=MOCK_S1_RESULT):
        response = client.post("/predict/doctype", json={
            "text": "Patient presents with chest pain and shortness of breath. "
                    "History of hypertension. Assessment: acute MI. Plan: admit.",
            "include_shap": False
        })
    assert response.status_code == 200
    data = response.json()
    assert "predicted_label" in data
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_doctype_too_short(client):
    response = client.post("/predict/doctype", json={
        "text": "hi",
        "include_shap": False
    })
    assert response.status_code == 422


def test_predict_doctype_too_long(client):
    response = client.post("/predict/doctype", json={
        "text": "x" * 50001,
        "include_shap": False
    })
    assert response.status_code == 422


def test_predict_specialty_valid(client):
    with patch("src.api.inference.run_stage1", return_value=MOCK_S1_RESULT), \
         patch("src.api.inference.run_stage2", return_value=MOCK_S2_RESULT):
        response = client.post("/predict/specialty", json={
            "text": "Patient presents with chest pain and shortness of breath. "
                    "History of hypertension. Assessment: acute MI. Plan: admit.",
            "include_shap": False
        })
    assert response.status_code == 200
    data = response.json()
    assert "stage1_label" in data
    assert "routed_to_stage2" in data


def test_predict_full_valid(client):
    with patch("src.api.inference.run_stage1", return_value=MOCK_S1_RESULT), \
         patch("src.api.inference.run_stage2", return_value=MOCK_S2_RESULT), \
         patch("src.api.inference.run_ner_pipeline", return_value=MOCK_NER_RESULT):
        response = client.post("/predict/full", json={
            "text": "Patient presents with chest pain and shortness of breath. "
                    "History of hypertension. Assessment: acute MI. Plan: admit.",
            "include_shap": False
        })
    assert response.status_code == 200
    data = response.json()
    assert "entities" in data
    assert "icd10_codes" in data
    assert "stage1_label" in data


def test_disable_shap_forces_include_shap_false(client, monkeypatch):
    monkeypatch.setattr("src.api.main.DISABLE_SHAP", True)
    text = "Patient presents with chest pain and shortness of breath. " * 3
    with patch("src.api.main.get_models", return_value={}), \
         patch("src.api.main.run_stage1", return_value=MOCK_S1_RESULT), \
         patch("src.api.main.run_stage2", return_value=MOCK_S2_RESULT) as mock_s2:
        response = client.post("/predict/specialty", json={"text": text, "include_shap": True})
    assert response.status_code == 200
    assert mock_s2.call_args.kwargs["include_shap"] is False
    assert response.json()["shap_html"] is None


def test_explain_returns_404_when_shap_disabled(client, monkeypatch):
    monkeypatch.setattr("src.api.main.DISABLE_SHAP", True)
    response = client.get("/explain/2", params={"text": "x" * 40})
    assert response.status_code == 404
