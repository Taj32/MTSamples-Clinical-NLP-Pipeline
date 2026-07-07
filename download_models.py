# download_models.py — runs at container startup to fetch model checkpoints
from pathlib import Path
from huggingface_hub import hf_hub_download

HF_USERNAME = "Hipps"
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

STAGE1_PATH = MODELS_DIR / "stage1_clinicalbert_BEST_focal_test0.528.pt"
STAGE2_PATH = MODELS_DIR / "stage2_clinicalbert_BEST_oldest.pt"

if not STAGE1_PATH.exists():
    print("Downloading Stage 1 model (~400MB)...", flush=True)
    hf_hub_download(
        repo_id=f"{HF_USERNAME}/clinical-nlp-mtsamples-stage1",
        filename="model.pt",
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    (MODELS_DIR / "model.pt").rename(STAGE1_PATH)
    print(f"Stage 1 saved to {STAGE1_PATH}", flush=True)
else:
    print(f"Stage 1 already present: {STAGE1_PATH}", flush=True)

if not STAGE2_PATH.exists():
    print("Downloading Stage 2 model (~400MB)...", flush=True)
    hf_hub_download(
        repo_id=f"{HF_USERNAME}/clinical-nlp-mtsamples-stage2",
        filename="model.pt",
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    (MODELS_DIR / "model.pt").rename(STAGE2_PATH)
    print(f"Stage 2 saved to {STAGE2_PATH}", flush=True)
else:
    print(f"Stage 2 already present: {STAGE2_PATH}", flush=True)

print("All models ready. Starting API...", flush=True)