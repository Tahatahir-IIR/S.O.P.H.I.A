"""
Build the training set: seed dialogues + her own conversation logs (filtered) → training/data/train.jsonl
in chat format for the trainer, plus a fixed held-out eval prompt list.

    py -3.10 training\build_dataset.py
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from core.memory import Memory  # noqa: E402

DATA = ROOT / "training" / "data"
SEED = DATA / "seed.jsonl"
LOGS = DATA / "logs.jsonl"
TRAIN = DATA / "train.jsonl"
SYSTEM_PROMPT = (ROOT / "persona" / "system_prompt.txt").read_text(encoding="utf-8").strip().format(
    user=config.USER_NAME, city=config.CITY)
FORBIDDEN = re.compile(r"(re:?zero|language model|\bAI\b|artificial intelligence|qwen|llama|gemma)", re.I)


def load(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    n_logs = Memory().export_training_pairs(LOGS)
    seed = load(SEED)
    logs = [x for x in load(LOGS) if not FORBIDDEN.search(x["assistant"]) and 6 <= len(x["assistant"]) <= 300]
    print(f"seed {len(seed)} | logs {n_logs} exported, {len(logs)} kept")
    rows = seed + logs
    random.seed(7)
    random.shuffle(rows)
    with open(TRAIN, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": x["user"]},
                {"role": "assistant", "content": x["assistant"]}]}, ensure_ascii=False) + "\n")
    print(f"train set: {len(rows)} → {TRAIN}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
