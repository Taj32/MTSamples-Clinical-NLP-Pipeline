$content = @'
#!/bin/bash
set -e

echo "=== Clinical NLP Pipeline Startup ==="

# Download models from HF Hub if not present
python - <<'PYEOF'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

HF_USERNAME = "Hipps"
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

STAGE1_PATH = MODELS_DIR / "stage1_clinicalbert_BEST_focal_test0.528.pt"
STAGE2_PATH = MODELS_DIR / "stage2_clinicalbert_BEST_oldest.pt"

if not STAGE1_PATH.exists():
    print("Downloading Stage 1 model (~400MB)...")
    hf_hub_download(
        repo_id=f"{HF_USERNAME}/clinical-nlp-mtsamples-stage1",
        filename="model.pt",
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    (MODELS_DIR / "model.pt").rename(STAGE1_PATH)
    print(f"Stage 1 model saved to {STAGE1_PATH}")
else:
    print(f"Stage 1 model already present: {STAGE1_PATH}")

if not STAGE2_PATH.exists():
    print("Downloading Stage 2 model (~400MB)...")
    hf_hub_download(
        repo_id=f"{HF_USERNAME}/clinical-nlp-mtsamples-stage2",
        filename="model.pt",
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    (MODELS_DIR / "model.pt").rename(STAGE2_PATH)
    print(f"Stage 2 model saved to {STAGE2_PATH}")
else:
    print(f"Stage 2 model already present: {STAGE2_PATH}")

print("All models ready.")
PYEOF

# Start the API
echo "Starting FastAPI server..."
exec python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
'@

# Write with Unix line endings (no BOM, LF only)
[System.IO.File]::WriteAllText(
    "$PWD\entrypoint.sh",
    $content.Replace("`r`n", "`n").Replace("`r", "`n")
)

Write-Host "Written. Verifying line endings..."
$bytes = [System.IO.File]::ReadAllBytes("$PWD\entrypoint.sh")
$crCount = ($bytes | Where-Object { $_ -eq 13 }).Count
Write-Host "Carriage return (CR) count: $crCount — should be 0"