# UPI Failure Classifier: Knowledge Distillation (Gemma teacher -> Gemma student)

A hands-on knowledge-distillation pipeline for a banking/UPI use case: classifying
why a transaction failed (insufficient funds, wrong VPA, bank timeout, NPCI switch
error, fraud block, etc.) from a short free-text remark, the kind you'd see in a
bank's transaction switch log or a customer-support ticket.

A large "teacher" model (`gemma-4-26B-A4B-it`) labels synthetic data with a full
probability distribution over categories. A small "student" model
(`gemma-4-E2B-it`) is then LoRA fine-tuned on the teacher's own generated
completions, so it can run the same classification far more cheaply.

## Why soft labels instead of just the category name

The teacher is only reachable over an OpenAI-compatible API (served locally via
vLLM), so its raw logits aren't available - this isn't classic Hinton-style
distillation with full access to model internals. Instead, the teacher is asked
to output a full probability distribution over all categories (via a JSON
schema), and that distribution *is* the soft-label signal the student trains on.
Many remarks are genuinely ambiguous (e.g. "timeout while validating MPIN" could
be `bank_server_timeout` or `invalid_mpin`), so the teacher is explicitly
instructed to spread probability across plausible categories rather than always
being confidently one-hot.

Fine-tuning the student on the teacher's generated text (not just copying a
single label) makes this sequence-level knowledge distillation: the student
learns to reproduce the teacher's full judgment, including its uncertainty.

## Pipeline

```
data/generate_data.py        -> data/transactions.csv        (synthetic labeled remarks)
teacher/label_with_teacher.py -> teacher/teacher_labels.jsonl  (teacher soft labels)
teacher/prepare_sft_data.py   -> data/sft_train.jsonl, data/sft_val.jsonl
student/train_lora.py         -> student/lora-adapter/        (LoRA fine-tuned student)
student/evaluate_student.py   -> agreement metrics on held-out val split
student/inspect_disagreements.py -> per-example diff vs. teacher/ground truth
```

1. **`data/generate_data.py`** - generates synthetic UPI failure remarks across
   10 categories (`categories.py`), including deliberately ambiguous examples
   that blend two categories' wording, since clean/separable data would make
   distillation uninteresting to study.
2. **`teacher/label_with_teacher.py`** - calls the teacher model (served via
   vLLM, OpenAI-compatible API) for every remark, asking for a probability per
   category plus a single best-guess category, with retries to work around an
   intermittent vLLM/GPU-batching decode quirk.
3. **`teacher/prepare_sft_data.py`** - turns the teacher's labels into SFT
   examples: the same system/user turns the teacher saw, plus a `model` turn
   whose content is the teacher's own JSON answer. Splits into train/val.
4. **`student/train_lora.py`** - LoRA fine-tunes the student on those
   completions. Note: this model is multimodal (separate `audio_tower` /
   `vision_tower` alongside the main `language_model` decoder), so
   `target_modules` is deliberately scoped to `language_model.layers.N....`
   only - matching on short names like `q_proj` alone would silently attach
   LoRA inside `audio_tower` instead (it has its own identically-named
   submodules), training zero real parameters.
5. **`student/evaluate_student.py`** - runs the fine-tuned student on the held-
   out validation split and reports agreement with both the synthetic ground
   truth and the teacher's own prediction, using the same methodology used to
   score the teacher, so the numbers are directly comparable.
6. **`student/inspect_disagreements.py`** - prints every validation mismatch
   alongside the teacher's top-3 probabilities, to distinguish "student made a
   genuinely worse call" from "student learned the teacher's own reasonable
   alternative judgment" or "near-tie case where the teacher itself was unsure."

## Setup

```
pip install -r requirements.txt
```

You'll need:
- A local copy of `gemma-4-E2B-it` (student) and `gemma-4-26B-A4B-it` (teacher).
- The teacher served locally via vLLM with an OpenAI-compatible API (see the
  docstring in `teacher/label_with_teacher.py` for the Docker command used).
- A CUDA GPU for the student's LoRA fine-tuning / inference steps.

Model and adapter paths are read from environment variables, defaulting to
local relative paths:

```
export STUDENT_MODEL_PATH=/path/to/gemma-4-E2B-it
export ADAPTER_PATH=/path/to/student/lora-adapter
```

## Running the pipeline

```
python data/generate_data.py
python teacher/label_with_teacher.py --workers 4
python teacher/prepare_sft_data.py
CUDA_VISIBLE_DEVICES=0 python student/train_lora.py
CUDA_VISIBLE_DEVICES=0 python student/evaluate_student.py
CUDA_VISIBLE_DEVICES=0 python student/inspect_disagreements.py
```

## Notes on a shared multi-GPU box

If you're running this on a shared/multi-tenant GPU server, `CUDA_VISIBLE_DEVICES`
is set at the process/environment level deliberately - `device_map` alone isn't
sufficient to keep a process off other GPUs in use by other jobs.
