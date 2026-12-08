"""
QLoRA fine-tune of the brain on training/data/train.jsonl. Runs in training/.venv (Python 3.11).

    training\.venv\Scripts\python.exe training\train_lora.py                # full run
    training\.venv\Scripts\python.exe training\train_lora.py --smoke        # 8 examples, 6 steps (checks the pipeline)

Base: Qwen/Qwen3-1.7B (HF). Output: training/adapters/<timestamp>/ (LoRA) and a merged fp16 model
in training/merged/<timestamp>/ for the Ollama import. ~5 GB VRAM: Sophia must be asleep.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training" / "data" / "train.jsonl"
BASE = "Qwen/Qwen3-1.7B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    if a.smoke:
        rows = rows[:8]
    if not rows:
        print("no training data; run build_dataset.py first")
        return
    print(f"{len(rows)} examples | base {BASE} | {'SMOKE' if a.smoke else 'full'} run")

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.pad_token or tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # render chat template without thinking blocks (Qwen3 supports enable_thinking=False)
    def render(ex):
        try:
            text = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}
    ds = Dataset.from_list(rows).map(render, remove_columns=["messages"])

    stamp = time.strftime("%Y%m%d-%H%M")
    out_dir = ROOT / "training" / "adapters" / stamp
    cfg = SFTConfig(
        output_dir=str(out_dir), num_train_epochs=a.epochs if not a.smoke else 1, max_steps=6 if a.smoke else -1,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=5, logging_steps=5, save_strategy="no", bf16=True, max_length=a.max_len,
        gradient_checkpointing=True, report_to=[], dataset_text_field="text", packing=False,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    t0 = time.time()
    trainer.train()
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"adapter → {out_dir}")

    if a.no_merge:
        return
    # merge into an fp16 model for Ollama (Ollama imports HF safetensors directly)
    del model, trainer
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(base, out_dir).merge_and_unload()
    mdir = ROOT / "training" / "merged" / stamp
    merged.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    (ROOT / "training" / "merged" / "LATEST").write_text(stamp, encoding="utf-8")
    print(f"merged fp16 model → {mdir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
