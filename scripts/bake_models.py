"""Download model files at image build time so the container runs offline."""
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

HF_USER = "Hipps"
BASE_MODEL = os.environ.get("BASE_MODEL", "emilyalsentzer/Bio_ClinicalBERT")
MODELS_DIR = Path("models")
TARGETS = {
    f"{HF_USER}/clinical-nlp-mtsamples-stage1": "stage1_clinicalbert_BEST_focal_test0.528.pt",
    f"{HF_USER}/clinical-nlp-mtsamples-stage2": "stage2_clinicalbert_BEST_oldest.pt",
}


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for repo, name in TARGETS.items():
        tmp = tempfile.mkdtemp()
        downloaded = hf_hub_download(repo_id=repo, filename="model.pt", local_dir=tmp)
        shutil.move(downloaded, MODELS_DIR / name)
        shutil.rmtree(tmp, ignore_errors=True)
        size_mb = (MODELS_DIR / name).stat().st_size / 1e6
        print(f"baked {name}: {size_mb:.0f} MB", flush=True)
    AutoTokenizer.from_pretrained(BASE_MODEL)
    AutoModel.from_pretrained(BASE_MODEL)
    print(f"baked base model {BASE_MODEL} into HF_HOME", flush=True)


if __name__ == "__main__":
    main()
