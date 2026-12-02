# tests/test_model.py
import pytest
import torch


def test_clinicalbert_forward_pass_stage1():
    """Model forward pass with dummy input — no checkpoint needed."""
    from src.model.clinicalbert_trainer import ChunkPoolClinicalBERT
    model = ChunkPoolClinicalBERT(n_classes=5, n_structural_features=0, dropout=0.0)
    model.eval()

    batch_size, n_chunks, seq_len = 2, 2, 512
    input_ids      = torch.zeros(batch_size, n_chunks, seq_len, dtype=torch.long)
    attention_mask = torch.ones(batch_size, n_chunks, seq_len, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)

    assert logits.shape == (batch_size, 5)
    assert not torch.isnan(logits).any()


def test_clinicalbert_forward_pass_stage2():
    from src.model.clinicalbert_trainer import ChunkPoolClinicalBERT
    model = ChunkPoolClinicalBERT(n_classes=11, n_structural_features=0, dropout=0.0)
    model.eval()

    batch_size, n_chunks, seq_len = 1, 3, 512
    input_ids      = torch.zeros(batch_size, n_chunks, seq_len, dtype=torch.long)
    attention_mask = torch.ones(batch_size, n_chunks, seq_len, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)

    assert logits.shape == (batch_size, 11)


def test_structural_features_extractor():
    from src.stage1_doctype.structural_features import (
        N_STRUCTURAL_FEATURES,
        extract_structural_features,
    )
    text = """PREOPERATIVE DIAGNOSIS: Appendicitis.
    PROCEDURE PERFORMED: Laparoscopic appendectomy.
    Patient was prepped and draped in the usual sterile fashion."""
    features = extract_structural_features(text)
    assert len(features) == N_STRUCTURAL_FEATURES
    # procedure markers should score higher than consult markers
    assert features[0] > features[1]  # procedure_score > consult_score


def test_focal_loss():
    import torch.nn.functional as F

    from src.model.clinicalbert_trainer import FocalLoss
    criterion = FocalLoss(gamma=2.0)
    logits = torch.randn(4, 5)
    labels = torch.randint(0, 5, (4,))
    loss = criterion(logits, labels)
    assert loss.item() > 0
    assert not torch.isnan(loss)