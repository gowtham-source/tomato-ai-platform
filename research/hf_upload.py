"""Upload the C3V model and our generated cache-equivalence dataset to the Hugging Face Hub.

  HF_TOKEN=... python research/hf_upload.py [--user=Gowtham25] [--dry]

Model repo  : <user>/tomato-c3v                  c3v.npz, verifier.py (numpy inference), results, card
Dataset repo: <user>/tomato-cache-equivalence    our Gemini-generated, judge-labelled pairs only. The public
              pairs used in training (PAWS, QQP, MRPC, STS-B) are NOT re-hosted; the card links their sources.
Splits follow training exactly (md5 of the seed query: <70 train, <85 validation, else test).
The token is read from the environment or the gitignored .env and is never printed.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARGS = dict(a.lstrip("-").split("=", 1) if "=" in a else (a.lstrip("-"), "1") for a in sys.argv[1:])
USER = ARGS.get("user", "Gowtham25")
MODEL_REPO, DATA_REPO = f"{USER}/tomato-c3v", f"{USER}/tomato-cache-equivalence"
FIELDS = ("a", "b", "label", "family", "category", "batch", "construct_label", "judge_reason", "answer_a")


def token() -> str:
    t = os.getenv("HF_TOKEN", "")
    if not t and (ROOT / ".env").exists():
        for line in open(ROOT / ".env", encoding="utf-8"):
            if line.startswith("HF_TOKEN="):
                t = line.split("=", 1)[1].strip()
    if not t:
        sys.exit("HF_TOKEN not set")
    return t


def split_of(group: str) -> str:
    b = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "train" if b < 70 else ("validation" if b < 85 else "test")


def build_dataset(out: Path) -> dict:
    counts = {}
    files = {s: open(out / "data" / f"{s}.jsonl", "w", encoding="utf-8") for s in ("train", "validation", "test")}
    for f in sorted((ROOT / "research" / "data").glob("domain_labeled*.jsonl")):
        batch = f.stem.replace("domain_labeled", "").lstrip("_") or "b1"
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            row = {"a": r["a"], "b": r["b"], "label": int(r["label"]),
                   "family": "paraphrase" if r.get("trick") == "paraphrase" else r.get("trick", ""),
                   "category": r.get("cat", ""), "batch": batch, "construct_label": int(r.get("construct_label", -1)),
                   "judge_reason": r.get("reason", ""), "answer_a": r.get("answer_a", "")}
            s = split_of(r.get("group") or r["a"])
            files[s].write(json.dumps({k: row[k] for k in FIELDS}, ensure_ascii=False) + "\n")
            counts[s] = counts.get(s, 0) + 1
    for fh in files.values():
        fh.close()
    return counts


def main():
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    tmp = Path(tempfile.mkdtemp(prefix="tomato_hf_"))
    try:
        (tmp / "model").mkdir()
        (tmp / "data" / "data").mkdir(parents=True)
        shutil.copy(ROOT / "tomato" / "models" / "c3v.npz", tmp / "model" / "c3v.npz")
        shutil.copy(ROOT / "tomato" / "verifier.py", tmp / "model" / "verifier.py")
        res = ROOT / "research" / "results" / "out_edge.json"
        if res.exists():
            shutil.copy(res, tmp / "model" / "results.json")
        shutil.copy(ROOT / "research" / "hf" / "MODEL_CARD.md", tmp / "model" / "README.md")
        counts = build_dataset(tmp / "data")
        shutil.copy(ROOT / "research" / "hf" / "DATASET_CARD.md", tmp / "data" / "README.md")
        print("dataset rows:", counts)
        if "dry" in ARGS:
            print("dry run, staged in", tmp)
            return
        api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(repo_id=MODEL_REPO, repo_type="model", folder_path=str(tmp / "model"),
                          commit_message="C3V cache verifier: weights, numpy inference, results")
        api.create_repo(DATA_REPO, repo_type="dataset", exist_ok=True, private=False)
        api.upload_folder(repo_id=DATA_REPO, repo_type="dataset", folder_path=str(tmp / "data"),
                          commit_message="Cache answer-equivalence pairs (Gemini-generated, two-judge labels)")
        print(f"https://huggingface.co/{MODEL_REPO}\nhttps://huggingface.co/datasets/{DATA_REPO}")
    finally:
        if "dry" not in ARGS:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
