"""Fine-tune a small open model into the search SLM (LoRA, answer-only loss).

    pip install -e ".[train]"
    python corpus/build.py --out out/corpus
    python train/train_lora.py --train out/corpus/train.jsonl --val out/corpus/dev.jsonl --out out/adapter

The recipe: LoRA r=32, alpha=64, dropout 0.05 on the attention and MLP projections,
2 epochs, learning rate 2e-4, bf16. Loss is computed only on the assistant's JSON,
so the model learns to write the answer and not to reproduce prompts.

Each example is rendered with the tokenizer's own chat template, thinking off,
which is exactly what the server renders at inference. A mismatch between the
training render and the serving render is the most common way a tuned router
loses accuracy between the notebook and production.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

DEFAULT_BASE = "Qwen/Qwen3.5-4B"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class AnswerOnly(Dataset):
    """Tokenizes chat rows and masks everything but the assistant's answer out of the loss."""

    def __init__(self, path: Path, tokenizer, max_len: int) -> None:
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        messages = self.rows[index]["messages"]
        prompt = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        answer = messages[-1]["content"] + self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        # Clip the prompt from the left so the answer always survives.
        prompt_ids = prompt_ids[-(self.max_len - len(answer_ids)) :]
        return {
            "input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids,
        }


def collate(tokenizer):
    def inner(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(item["input_ids"]) for item in batch)
        pad = tokenizer.pad_token_id
        ids = [item["input_ids"] + [pad] * (width - len(item["input_ids"])) for item in batch]
        labels = [item["labels"] + [-100] * (width - len(item["labels"])) for item in batch]
        mask = [[1] * len(item["input_ids"]) + [0] * (width - len(item["input_ids"])) for item in batch]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }

    return inner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/adapter"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-steps", type=int, default=-1, help="for a smoke run")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    has_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16 if has_cuda else torch.float32
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train = AnswerOnly(args.train, tokenizer, args.max_len)
    val = AnswerOnly(args.val, tokenizer, args.max_len) if args.val else None
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            logging_steps=10,
            eval_strategy="epoch" if val is not None else "no",
            save_strategy="no",
            bf16=has_cuda,
            seed=args.seed,
            report_to=[],
        ),
        train_dataset=train,
        eval_dataset=val,
        data_collator=collate(tokenizer),
    )
    trainer.train()
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"adapter saved to {args.out}")


if __name__ == "__main__":
    main()
