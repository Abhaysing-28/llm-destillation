"""
Labels every synthetic transaction remark using a large "teacher" model
(gemma-4-26B-A4B-it, served locally via vLLM), asking it for a full
probability distribution over the fixed category set rather than just a
single label.

This is the key trick for doing knowledge distillation against a model you
only talk to over an API: you don't get the teacher's raw logits (unlike
classic Hinton-style distillation with full access to the model internals),
so the probability distribution the teacher reports *is* the soft-label
signal the student will be trained on.

The teacher is served locally via vLLM with an OpenAI-compatible API:
    docker run -d --name gemma4-teacher --runtime nvidia --ipc=host \
      --shm-size 16G --gpus '"device=0"' -p 8091:8000 \
      -v /path/to/models/gemma-4-26B-A4B-it:/model \
      vllm/vllm-openai:v0.26.0 --model /model --served-model-name gemma4-teacher \
      --dtype bfloat16 --max-model-len 8192 --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.90 --trust-remote-code --enable-auto-tool-choice \
      --tool-call-parser gemma4 --reasoning-parser gemma4 --host 0.0.0.0 --port 8000

Run: python teacher/label_with_teacher.py [--limit N] [--workers 4]
Output: teacher/teacher_labels.jsonl

Retries (up to 3 attempts, greedy then temperature=0.4) work around an
intermittent vLLM/GPU-batching quirk where a small fraction of requests get
stuck repeating whitespace tokens instead of closing the JSON cleanly -
observed empirically: different row IDs failed on each run even at
temperature=0, consistent with batching-induced floating point
non-determinism rather than any specific "hard" input.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from categories import CATEGORIES

MODEL = "gemma4-teacher"
BASE_URL = "http://localhost:8091/v1"
MAX_RETRIES = 3

SYSTEM_PROMPT = (
    "You are a senior UPI/payments operations analyst. Given a short failure "
    "remark from a bank's transaction switch log, estimate how likely each "
    "failure category is. Many remarks are ambiguous or mention more than one "
    "plausible cause - reflect that honestly with a spread-out distribution "
    "rather than putting all probability on one category."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "probabilities": {
            "type": "object",
            "properties": {cat: {"type": "number"} for cat in CATEGORIES},
            "required": CATEGORIES,
            "additionalProperties": False,
        },
        "predicted_category": {"type": "string", "enum": CATEGORIES},
    },
    "required": ["probabilities", "predicted_category"],
    "additionalProperties": False,
}


def label_one(client, row):
    remark = row["remark"]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Remark: \"{remark}\"\n\n"
            "Give a probability for every category (they should sum to "
            "roughly 1.0) and your single best-guess category."
        )},
    ]

    last_err = None
    for attempt in range(MAX_RETRIES):
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=1024,
            temperature=0 if attempt == 0 else 0.4,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "failure_label", "schema": SCHEMA},
            },
        )
        text = response.choices[0].message.content
        try:
            parsed = json.loads(text)
            break
        except json.JSONDecodeError as e:
            last_err = e
    else:
        raise last_err

    probs = parsed["probabilities"]
    total = sum(probs.values()) or 1.0
    probs = {k: v / total for k, v in probs.items()}  # renormalize defensively

    return {
        "id": row["id"],
        "remark": remark,
        "true_category": row["true_category"],
        "teacher_probs": probs,
        "teacher_predicted": parsed["predicted_category"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only label the first N rows (useful for a quick/cheap test run).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent API calls.")
    args = parser.parse_args()

    data_path = Path(__file__).resolve().parents[1] / "data" / "transactions.csv"
    with open(data_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    client = OpenAI(base_url=BASE_URL, api_key="EMPTY")
    out_path = Path(__file__).resolve().parent / "teacher_labels.jsonl"

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(label_one, client, row): row for row in rows}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Teacher-labeling"):
            try:
                results.append(future.result())
            except Exception as e:
                row = futures[future]
                print(f"\nFailed on id={row['id']}: {e}", file=sys.stderr)

    results.sort(key=lambda r: int(r["id"]))
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    agree = sum(1 for r in results if r["teacher_predicted"] == r["true_category"])
    print(f"\nLabeled {len(results)}/{len(rows)} rows -> {out_path}")
    print(f"Teacher agreed with synthetic ground truth on {agree}/{len(results)} ({agree / len(results):.1%}).")


if __name__ == "__main__":
    main()
