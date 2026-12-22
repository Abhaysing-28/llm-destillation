"""
Prints every validation example where the student's predicted_category
disagrees with the synthetic ground truth, alongside the teacher's own
prediction/top-3 probabilities, so you can tell "student made a genuinely
different/worse call" apart from "student correctly learned the teacher's
own (reasonable) alternative judgment" or "near-tie case where the
teacher's own top-2 margin was already razor-thin".

Run: CUDA_VISIBLE_DEVICES=0 python student/inspect_disagreements.py
"""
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
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    base_dir = Path(__file__).resolve().parents[1]
    with open(base_dir / "teacher" / "teacher_labels.jsonl", encoding="utf-8") as f:
        teacher_rows = [json.loads(l) for l in f]
    teacher_by_remark = {r["remark"]: r for r in teacher_rows}

    with open(base_dir / "data" / "sft_val.jsonl", encoding="utf-8") as f:
        val_texts = [json.loads(l)["text"] for l in f]

    mismatches = []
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
        except Exception:
            print(f"PARSE FAIL on remark: {remark}")
            continue

        row = teacher_by_remark.get(remark)
        if not row:
            continue

        student_pred = parsed["predicted_category"]
        if student_pred != row["true_category"]:
            mismatches.append({
                "remark": remark,
                "true_category": row["true_category"],
                "teacher_predicted": row["teacher_predicted"],
                "teacher_top3": sorted(row["teacher_probs"].items(), key=lambda x: -x[1])[:3],
                "student_predicted": student_pred,
                "student_top3": sorted(parsed["probabilities"].items(), key=lambda x: -x[1])[:3],
            })

    print(f"\n=== {len(mismatches)} disagreement(s) with true_category ===\n")
    for m in mismatches:
        teacher_also_wrong = m["teacher_predicted"] != m["true_category"]
        same_as_teacher = m["student_predicted"] == m["teacher_predicted"]
        print(m["remark"])
        print(f"  true_category:      {m['true_category']}")
        print(f"  teacher predicted:  {m['teacher_predicted']}  (teacher top3: {m['teacher_top3']})")
        print(f"  student predicted:  {m['student_predicted']}  (student top3: {m['student_top3']})")
        tag = []
        if teacher_also_wrong:
            tag.append("teacher ALSO disagreed with true_category")
        if same_as_teacher:
            tag.append("student matches TEACHER's own judgment")
        print(f"  -> {' | '.join(tag) if tag else 'student diverged independently'}")
        print()


if __name__ == "__main__":
    main()
