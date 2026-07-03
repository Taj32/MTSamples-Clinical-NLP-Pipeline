# push_models_to_hub.py
from huggingface_hub import HfApi, create_repo
import os

HF_USERNAME = "Hipps"  # replace with your actual HF username
REPO_PREFIX = f"{HF_USERNAME}/clinical-nlp-mtsamples"

api = HfApi()

# Create repos
for suffix in ["stage1", "stage2"]:
    repo_id = f"{REPO_PREFIX}-{suffix}"
    try:
        create_repo(repo_id, private=False, exist_ok=True)
        print(f"Created/confirmed repo: {repo_id}")
    except Exception as e:
        print(f"Repo {repo_id}: {e}")

# Upload Stage 1 checkpoint
print("\nUploading Stage 1 model...")
api.upload_file(
    path_or_fileobj="models/stage1_clinicalbert_BEST_20260630_124540.pt",
    path_in_repo="model.pt",
    repo_id=f"{REPO_PREFIX}-stage1",
)
print("Stage 1 uploaded.")

# Upload Stage 2 checkpoint
print("\nUploading Stage 2 model...")
api.upload_file(
    path_or_fileobj="models/stage2_clinicalbert_BEST_oldest.pt",
    path_in_repo="model.pt",
    repo_id=f"{REPO_PREFIX}-stage2",
)
print("Stage 2 uploaded.")

print(f"\nDone. Models available at:")
print(f"  https://huggingface.co/{REPO_PREFIX}-stage1")
print(f"  https://huggingface.co/{REPO_PREFIX}-stage2")