"""
Phase 6 — BERT Fine-tuning
============================
Fine-tune BERT for extractive QA on PDF chunks.
Uses HuggingFace transformers + SQuAD-style data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForQuestionAnswering,
    TrainingArguments, Trainer, default_data_collator
)
from pathlib import Path
import json


MODEL_NAME = "bert-base-uncased"
SAVE_PATH  = "saved_models/bert_qa"


class SQuADDataset(Dataset):
    """SQuAD-format dataset for BERT QA fine-tuning."""

    def __init__(self, data: list, tokenizer, max_len: int = 384):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.examples  = []

        for item in data:
            encoding = tokenizer(
                item["question"],
                item["context"],
                max_length=max_len,
                truncation=True,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt"
            )
            self.examples.append({
                "input_ids":      encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "token_type_ids": encoding["token_type_ids"].squeeze(),
                "start_positions": torch.tensor(item.get("start", 0)),
                "end_positions":   torch.tensor(item.get("end", 0))
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def fine_tune_bert(train_data: list, val_data: list, epochs: int = 3):
    """Full BERT fine-tuning pipeline."""
    print(f"Loading tokenizer and model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    train_ds = SQuADDataset(train_data, tokenizer)
    val_ds   = SQuADDataset(val_data,   tokenizer)

    args = TrainingArguments(
        output_dir=SAVE_PATH,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir="./logs",
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator
    )

    print("Starting BERT fine-tuning...")
    trainer.train()
    trainer.save_model(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)
    print(f"Fine-tuned BERT saved to: {SAVE_PATH}")
    return model, tokenizer


def load_fine_tuned(path: str = SAVE_PATH):
    """Load the saved fine-tuned model."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    model     = AutoModelForQuestionAnswering.from_pretrained(path)
    model.eval()
    return model, tokenizer


def predict(question: str, context: str, model=None, tokenizer=None):
    """Run inference on a single QA pair."""
    if model is None or tokenizer is None:
        model, tokenizer = load_fine_tuned()

    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)

    start = outputs.start_logits.argmax()
    end   = outputs.end_logits.argmax() + 1
    tokens = inputs["input_ids"][0][start:end]
    return tokenizer.decode(tokens, skip_special_tokens=True)


if __name__ == "__main__":
    # Demo — needs real SQuAD-format data
    sample = [{"question": "What is BERT?", "context": "BERT is a transformer model.", "start": 0, "end": 5}]
    print("BERT fine-tune pipeline ready.")
    print("Provide SQuAD-format JSON data to fine_tune_bert(train_data, val_data)")
