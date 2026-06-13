"""Upload folder app ke Hugging Face Space (dipanggil oleh GitHub Actions).

Membuat Space (Docker) bila belum ada, lalu meng-upload isi dsp-heart-failure-app/.
Memerlukan env:
  HF_TOKEN  - write token Hugging Face (GitHub Secret)
  HF_SPACE  - id Space, mis. "username/heart-failure-risk-predictor" (GitHub Variable)
"""
import os

from huggingface_hub import HfApi

space = os.environ["HF_SPACE"]
api = HfApi(token=os.environ["HF_TOKEN"])

api.create_repo(repo_id=space, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(
    folder_path="dsp-heart-failure-app",
    repo_id=space,
    repo_type="space",
    commit_message="Auto-deploy from GitHub Actions",
    ignore_patterns=["DEPLOY.md", "LOOKER_SETUP.md", ".env*", "__pycache__", "*.pyc"],
)
print("Berhasil deploy app ke Space:", space)
