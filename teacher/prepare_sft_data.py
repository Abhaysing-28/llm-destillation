"""
Turns teacher/teacher_labels.jsonl into SFT training examples for the student.

Each example is the same 3-turn conversation the teacher was asked to label
with (system/user), plus a "model" turn whose content is the teacher's own
JSON answer (probabilities + predicted_category). Fine-tuning the student on
these teacher-generated completions is sequence-level knowledge distillation:
since we don't have the teacher's raw logits, its output text *is* the
soft-label signal we train on.

Run: python teacher/prepare_sft_data.py
Output: data/sft_train.jsonl, data/sft_val.jsonl
"""
import json
import os
import random
from pathlib import Path

from transformers import AutoTokenizer

SYSTEM_PROMPT = (
    "You are a senior UPI/payments operations analyst. Given a short failure "
    "remark from a bank's transaction switch log, estimate how likely each "
    "failure category is. Many remarks are ambiguous or mention more than one "
    "plausible cause - reflect that honestly with a spread-out distribution "
    "rather than putting all probability on one category."
)

MODEL_PATH = os.environ.get("STUDENT_MODEL_PATH", "./models/gemma-4-E2B-it")
VAL_FRACTION = 0.1
SEED = 42


def build_example(tok, row):
    remark = row["remark"]
    probs = {k: round(v, 2) for k, v in row["teacher_probs"].items()}
    target = json.dumps(
        {"probabilities": probs, "predicted_category": row["teacher_predicted"]},
        separators=(",", ":"),
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Remark: \"{remark}\"\n\n"
            "Give a probability for every category (they should sum to "
            "roughly 1.0) and your single best-guess category."
        )},
        {"role": "model", "content": target},
    ]
    text = tok.apply_chat_template(messages, tokenize=False)
    return {"text": text}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    base_dir = Path(__file__).resolve().parent
    with open(base_dir / "teacher_labels.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    random.seed(SEED)
    random.shuffle(rows)
    n_val = int(len(rows) * VAL_FRACTION)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    out_dir = base_dir.parent / "data"
    for name, split in [("sft_train.jsonl", train_rows), ("sft_val.jsonl", val_rows)]:
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for row in split:
                f.write(json.dumps(build_example(tok, row)) + "\n")
        print(f"Wrote {len(split)} rows -> {out_dir / name}")


if __name__ == "__main__":
    main()
