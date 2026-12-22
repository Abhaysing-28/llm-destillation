"""
Evaluates the student on the held-out validation split, comparing its
predicted_category against both the synthetic ground truth and the teacher's
own prediction - same methodology used to score the teacher, so the numbers
are directly comparable.

Pass --baseline to evaluate the bare base model (no LoRA adapter attached),
to get a pre-fine-tuning baseline for comparison against the fine-tuned run.

Run (fine-tuned):  CUDA_VISIBLE_DEVICES=0 python student/evaluate_student.py
Run (baseline):    CUDA_VISIBLE_DEVICES=0 python student/evaluate_student.py --baseline
"""
import argparse
import json
import os
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("STUDENT_MODEL_PATH", "./models/gemma-4-E2B-it")
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "./student/lora-adapter")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="Evaluate the bare base model, skipping the LoRA adapter (pre-fine-tuning baseline).")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0},
    )
    if args.baseline:
        model = base_model
        mode = "BASELINE (no adapter)"
    else:
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        mode = f"FINE-TUNED (adapter: {ADAPTER_PATH})"
    model.eval()
    print(f"Mode: {mode}")
    print(f"Base model: {MODEL_PATH}")

    base_dir = Path(__file__).resolve().parents[1]
    with open(base_dir / "teacher" / "teacher_labels.jsonl", encoding="utf-8") as f:
        teacher_rows = {json.loads(l)["id"]: json.loads(l) for l in f}

    with open(base_dir / "data" / "sft_val.jsonl", encoding="utf-8") as f:
        val_texts = [json.loads(l)["text"] for l in f]

    agree_true = 0
    agree_teacher = 0
    parse_fail = 0
    total = len(val_texts)

    for text in val_texts:
        prompt = text.split("<|turn>model")[0] + "<|turn>model\n"
        remark_match = re.search(r'Remark: "(.*?)"', prompt)
        remark = remark_match.group(1) if remark_match else None

        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        gen_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        try:
            parsed = json.loads(gen_text.strip())
            student_pred = parsed["predicted_category"]
        except Exception:
            parse_fail += 1
            print(f"PARSE FAIL on remark: {remark}\n  raw output: {gen_text[:200]!r}\n")
            continue

        matching_row = next((r for r in teacher_rows.values() if r["remark"] == remark), None)
        if matching_row:
            if student_pred == matching_row["true_category"]:
                agree_true += 1
            if student_pred == matching_row["teacher_predicted"]:
                agree_teacher += 1

    print(f"\n=== {mode} ===")
    print(f"Total val examples: {total}")
    print(f"Parse failures: {parse_fail}")
    print(f"Agrees with TRUE category: {agree_true}/{total} ({agree_true/total:.1%})")
    print(f"Agrees with TEACHER prediction: {agree_teacher}/{total} ({agree_teacher/total:.1%})")


if __name__ == "__main__":
    main()
