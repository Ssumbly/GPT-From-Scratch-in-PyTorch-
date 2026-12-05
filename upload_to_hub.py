"""Upload the trained checkpoint and model card to HuggingFace Hub.

This script is NOT run as part of the build — it needs your own account.

Setup:
    pip install huggingface_hub
    # create a write token at https://huggingface.co/settings/tokens
    export HF_TOKEN=hf_...
    export HF_USERNAME=<your-huggingface-username>

Run:
    python upload_to_hub.py [--repo-name gpt-from-scratch-tinyshakespeare] [--private]

It creates the repo (if needed) and uploads the best checkpoint, the model
card (as README.md, which is how HuggingFace renders model cards), the model
and tokenizer source, and the metrics JSON.
"""

import argparse
import os

from huggingface_hub import HfApi, create_repo

FILES = [
    ("checkpoints/best_cosine_lr.pt", "best_cosine_lr.pt"),
    ("MODEL_CARD.md", "README.md"),  # HF renders the repo README as the model card
    ("src/model.py", "model.py"),
    ("src/tokenizer.py", "tokenizer.py"),
    ("results/metrics_cosine_lr.json", "metrics_cosine_lr.json"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-name", default="gpt-from-scratch-tinyshakespeare")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    username = os.environ.get("HF_USERNAME")
    if not token or not username:
        raise SystemExit("Set HF_TOKEN and HF_USERNAME environment variables first "
                         "(see the docstring at the top of this file).")

    repo_id = f"{username}/{args.repo_name}"
    create_repo(repo_id, token=token, private=args.private, exist_ok=True,
                repo_type="model")
    api = HfApi(token=token)
    root = os.path.dirname(os.path.abspath(__file__))
    for local, remote in FILES:
        path = os.path.join(root, local)
        if not os.path.exists(path):
            print(f"skip (missing): {local}")
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=remote,
                        repo_id=repo_id, repo_type="model")
        print(f"uploaded {local} -> {remote}")
    print(f"done: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
