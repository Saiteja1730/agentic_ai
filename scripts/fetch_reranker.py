"""Fetch the ONNX cross-encoder used for reranking (91 MB, not committed).

    python scripts/fetch_reranker.py
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Xenova/ms-marco-MiniLM-L-6-v2"
TARGET = Path(__file__).resolve().parents[1] / "backend" / "models" / "ce-minilm-l6"


def main() -> None:
    for filename in ("onnx/model.onnx", "tokenizer.json", "config.json"):
        path = hf_hub_download(repo_id=REPO, filename=filename, local_dir=str(TARGET))
        print("saved", path)


if __name__ == "__main__":
    main()
