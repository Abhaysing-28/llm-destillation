"""
LoRA fine-tunes the student model (gemma-4-E2B-it) on the teacher's
generated JSON completions (data/sft_train.jsonl, data/sft_val.jsonl).

Architecture note: this model is multimodal (separate audio_tower /
vision_tower sub-networks alongside the main language_model decoder).
`target_modules` below is a regex deliberately scoped to
`language_model.layers.N....` only - an earlier attempt that just matched
on short names like "q_proj" ended up attaching LoRA exclusively inside
audio_tower (which also happens to have q_proj/k_proj/... submodules,
wrapped in a custom Gemma4ClippableLinear class), silently training zero
real parameters for 3 epochs with grad_norm staying at 0 throughout. Scope
your target_modules tightly on multimodal checkpoints - a plausible-looking
match count is not proof you've hit the right submodules.

Run: CUDA_VISIBLE_DEVICES=0 python student/train_lora.py
Output: student/lora-adapter/ (override paths below via env vars if needed)
"""
import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_PATH = os.environ.get("STUDENT_MODEL_PATH", "./models/gemma-4-E2B-it")
OUTPUT_DIR = os.environ.get("ADAPTER_PATH", "./student/lora-adapter")


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )

    train_ds = load_dataset("json", data_files="data/sft_train.jsonl", split="train")
    val_ds = load_dataset("json", data_files="data/sft_val.jsonl", split="train")

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        task_type="CAUSAL_LM",
    )

    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_config,
        processing_class=tok,
    )

    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"\nSaved LoRA adapter -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
