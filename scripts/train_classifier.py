"""
XLM-R 多语言毒性分类器完整训练脚本
数据: textdetox/multilingual_toxicity_dataset
字段: text(str), toxic(int64: 0/1)
"""

import os, numpy as np, torch
from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ── 配置 ──────────────────────────────────────────────────────────────
MODEL_NAME  = "xlm-roberta-large"
OUTPUT_DIR  = "/root/autodl-tmp/outputs/xlmr_toxicity_classifier"
BATCH_SIZE  = 16
MAX_LENGTH  = 128
EPOCHS      = 3
LR          = 2e-5
SEED        = 42
# 只用论文中的9种语言，与论文保持一致
TRAIN_LANGS = ["en", "ru", "uk", "de", "es", "am", "zh", "ar", "hi"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)

# ── 1. 加载并合并数据 ──────────────────────────────────────────────────
print("=" * 60)
print("Step 1: Loading dataset...")
raw = load_dataset("textdetox/multilingual_toxicity_dataset")

# 合并9语言，按8:1:1切分 train/val/test
all_splits = []
for lang in TRAIN_LANGS:
    ds = raw[lang]
    # 先shuffle再split
    ds = ds.shuffle(seed=SEED)
    split = ds.train_test_split(test_size=0.2, seed=SEED)
    val_test = split["test"].train_test_split(test_size=0.5, seed=SEED)
    all_splits.append({
        "train": split["train"],
        "val":   val_test["train"],
        "test":  val_test["test"],
    })

train_ds = concatenate_datasets([s["train"] for s in all_splits]).shuffle(seed=SEED)
val_ds   = concatenate_datasets([s["val"]   for s in all_splits])
test_ds  = concatenate_datasets([s["test"]  for s in all_splits])

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
# 标签分布检查
labels = np.array(train_ds["toxic"])
print(f"Train label dist — toxic: {labels.sum()} ({labels.mean():.1%}) | neutral: {(1-labels).sum()}")

# ── 2. Tokenize ────────────────────────────────────────────────────────
print("\nStep 2: Tokenizing...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,   # DataCollator 动态padding
    )

train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
val_ds   = val_ds.map(tokenize,   batched=True, remove_columns=["text"])
test_ds  = test_ds.map(tokenize,  batched=True, remove_columns=["text"])

# 字段改名：toxic → labels (Trainer要求)
train_ds = train_ds.rename_column("toxic", "labels")
val_ds   = val_ds.rename_column("toxic",   "labels")
test_ds  = test_ds.rename_column("toxic",  "labels")

train_ds.set_format("torch")
val_ds.set_format("torch")
test_ds.set_format("torch")

# ── 3. 模型 ────────────────────────────────────────────────────────────
print("\nStep 3: Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "neutral", 1: "toxic"},
    label2id={"neutral": 0, "toxic": 1},
)

# ── 4. 评估函数 ────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_toxic": f1_score(labels, preds, pos_label=1),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

# ── 5. 训练参数 ────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=32,
    learning_rate=LR,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=True,                          # 3090 开启混合精度
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    logging_steps=100,
    report_to="none",                   # 不用wandb
    seed=SEED,
    dataloader_num_workers=4,
)

# ── 6. Trainer ─────────────────────────────────────────────────────────
print("\nStep 4: Starting training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

trainer.train()

# ── 7. 测试集评估 ──────────────────────────────────────────────────────
print("\nStep 5: Evaluating on test set...")
preds_output = trainer.predict(test_ds)
preds = np.argmax(preds_output.predictions, axis=-1)
labels_arr = preds_output.label_ids

print("\n[Test Set Results]")
print(classification_report(labels_arr, preds, target_names=["neutral", "toxic"]))

# ── 8. 保存模型 ────────────────────────────────────────────────────────
save_path = os.path.join(OUTPUT_DIR, "best_model")
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)
print(f"\nModel saved to: {save_path}")
print("=" * 60)
print("Training complete!")
