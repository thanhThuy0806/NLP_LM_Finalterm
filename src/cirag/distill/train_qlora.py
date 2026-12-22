"""
[Task D6] Fine-tune Student Qwen2.5-7B-Instruct bằng QLoRA 4-bit (NF4) trên Kaggle T4.
=======================================================================================
Bám sát docs/03_qlora_plan.md (Công thức 7–8, Appendix B.4):
  - Base model : Qwen/Qwen2.5-7B-Instruct (4-bit NF4, double_quant, fp16 compute)
  - LoRA       : r=16, alpha=32, dropout=0.05, all 7 linear layers
  - Loss mask  : label = -100 cho toàn bộ token ngoài lượt `assistant` (chỉ học y_t)
  - Độ dài     : max_seq_len=3072 (giữ trọn 99.1% mẫu từ D5 không bị cắt lượt assistant)
  - An toàn T4 : per_device_batch=1, grad_accum=8, gradient_checkpointing=True,
                 paged_adamw_8bit, fp16=True, max_grad_norm=1.0

Ví dụ chạy:
  # 1. Sanity test 20 bước (đo VRAM & tốc độ theo checklist mục 10 của 03_qlora_plan.md):
  CUDA_VISIBLE_DEVICES=0 python src/cirag/distill/train_qlora.py \
      --train_file outputs/sft/sft_train.jsonl \
      --output_dir outputs/adapters/student_qwen7b_test20 \
      --max_steps 20

  # 2. Huấn luyện chính thức 2 epoch (~82 bước trên 331 mẫu, ~20–30 phút trên 1x T4):
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python src/cirag/distill/train_qlora.py \
      --train_file outputs/sft/sft_train.jsonl \
      --output_dir outputs/adapters/student_qwen7b_qlora \
      --epochs 2 --r 16 --alpha 32 --lr 2e-4 --max_seq_len 3072
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ==============================================================================
# 1. TOKENIZE & CHE LOSS (LABEL = -100) THEO CÔNG THỨC 8
# ==============================================================================

def tokenize_and_mask_chatml(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 3072,
) -> Dict[str, List[int]]:
    """Chỉ tính loss trên các lượt `assistant` (y_t); mask -100 toàn bộ system & user (o_t)."""
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)

    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_prompt = tokenizer.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True
        )
        prefix_with_asst = tokenizer.apply_chat_template(
            messages[: i + 1], tokenize=False, add_generation_prompt=False
        )
        start_idx = len(tokenizer(prefix_prompt, add_special_tokens=False)["input_ids"])
        end_idx = len(tokenizer(prefix_with_asst, add_special_tokens=False)["input_ids"])
        start_idx = min(start_idx, len(full_ids))
        end_idx = min(end_idx, len(full_ids))
        for j in range(start_idx, end_idx):
            labels[j] = full_ids[j]

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class CIRAGSFTDataset(Dataset):
    """Dataset ChatML đã tokenize sẵn và loại bỏ mẫu bị zero-label sau khi cắt max_seq_len."""

    def __init__(self, jsonl_path: str, tokenizer: Any, max_seq_len: int = 3072):
        self.samples: List[Dict[str, List[int]]] = []
        raw_rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))

        dropped_zero = 0
        trunc_count = 0
        for row in raw_rows:
            msgs = row.get("messages")
            if not msgs:
                continue
            enc = tokenize_and_mask_chatml(msgs, tokenizer, max_seq_len=max_seq_len)
            active_tokens = sum(1 for x in enc["labels"] if x != -100)
            if active_tokens == 0:
                dropped_zero += 1
                continue
            if len(enc["input_ids"]) == max_seq_len:
                trunc_count += 1
            self.samples.append(enc)

        print(
            f"[DATASET] Nạp {len(self.samples)}/{len(raw_rows)} mẫu hợp lệ "
            f"(loại zero-label: {dropped_zero} | chạm ngưỡng {max_seq_len}: {trunc_count})"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class MaskedCausalLMCollator:
    """Pad động theo chiều dài dài nhất trong batch; pad labels bằng -100."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# ==============================================================================
# 2. HÀM CHÍNH HUẤN LUYỆN QLORA
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="[Task D6] QLoRA SFT for Qwen2.5-7B-Instruct Student.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train_file", default="outputs/sft/sft_train.jsonl")
    parser.add_argument("--output_dir", default="outputs/adapters/student_qwen7b_qlora")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Đặt 20 để chạy sanity test; -1 để chạy theo --epochs")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--r", type=int, default=16, help="LoRA rank (16 hoặc 32)")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha (thường = 2 * r)")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=3072)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--save_steps", type=int, default=25)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", default=None, help="Đường dẫn checkpoint hoặc 'auto'")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer
    print(f"[D6] Đang nạp tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Dataset
    train_dataset = CIRAGSFTDataset(args.train_file, tokenizer, max_seq_len=args.max_seq_len)
    if len(train_dataset) == 0:
        raise RuntimeError("Dataset rỗng sau khi tokenize/mask! Kiểm tra lại --train_file và --max_seq_len.")

    # 3. Model 4-bit NF4 (chuẩn T4: compute_dtype=float16)
    print(f"[D6] Đang nạp base model 4-bit NF4: {args.model_id}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False  # Bắt buộc tắt khi bật gradient checkpointing
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # 4. Gắn LoRA Adapter
    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. TrainingArguments
    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(args.warmup_ratio * max(1, int(len(train_dataset) * args.epochs // (args.batch_size * args.grad_accum))))),
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        data_collator=MaskedCausalLMCollator(tokenizer.pad_token_id),
    )

    # Xử lý resume nếu có
    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt == "auto":
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume_ckpt = str(ckpts[-1]) if ckpts else None
        if resume_ckpt:
            print(f"[D6] Tự động resume từ checkpoint: {resume_ckpt}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    print(f"[D6] Bắt đầu huấn luyện QLoRA (r={args.r}, alpha={args.alpha}, lr={args.lr}, max_seq_len={args.max_seq_len})...")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_s = round(time.time() - t0, 2)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # 6. Lưu Adapter LoRA cuối cùng (chỉ ~160 MB) + Tokenizer + Báo cáo thông số
    final_adapter_dir = out_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    summary = {
        "base_model": args.model_id,
        "train_file": args.train_file,
        "num_train_samples": len(train_dataset),
        "lora_r": args.r,
        "lora_alpha": args.alpha,
        "lora_dropout": args.dropout,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "global_steps": train_result.global_step,
        "train_loss": round(float(train_result.training_loss), 4),
        "peak_vram_gb": peak_vram_gb,
        "runtime_seconds": elapsed_s,
        "final_adapter_dir": str(final_adapter_dir),
    }
    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HOÀN TẤT TASK D6 (QLoRA STUDENT) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[OK] Đã lưu LoRA Adapter tại: {final_adapter_dir}")


if __name__ == "__main__":
    main()
