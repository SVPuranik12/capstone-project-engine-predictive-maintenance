
# 1. Library import
from huggingface_hub import HfApi
import os

# 2. Authentication with HuggingFace API
api = HfApi(token=os.getenv("HF_TOKEN"))

# 3. Uploading model deployment contents to HuggingFace space
api.upload_folder(
    folder_path="predictive_maintenance_project/model_deployment",       # the local folder containing your files
    repo_id="svpuranik/capstone-project-engine-predictive-maintenance",  # the target repo
    repo_type="space",                                                   # Repository type - Space
    path_in_repo="",                                                     # optional: subfolder path inside the repo
    commit_message=f"Uploading deployment contents to HuggingFace Repo"
)
