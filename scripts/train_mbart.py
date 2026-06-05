"""
mBART 多语言去毒化模型微调
对应论文: mBART-mParaDetox baseline
"""

import os, numpy as np, torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import evaluate

# ── 配置 ──────────────────────────────────────────────────────────────
MODEL_NAME  = "facebook/mbart-large-50-many-to-many-mmt"
OUTPUT_DIR  = "/root/autodl-tmp/outputs/mbart_detox"
BATCH_SIZE  = 8
MAX_LEN     = 128
EPOCHS      = 5
LR          = 3e-5
SEED        = 42

LANG_CODES = {
    "en": "en_XX", "ru": "ru_RU", "uk": "uk_UA",
    "de": "de_DE", "es": "es_XX", "zh": "zh_CN",
    "ar": "ar_AR", "hi": "hi_IN", "am": "am_ET",
}
LANGS = list(LANG_CODES.keys())

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)

# ── 1. 加载数据 ────────────────────────────────────────────────────────
print("=" * 60)
print("Step 1: Loading datasets...")
train_raw = load_dataset("textdetox/multilingual_paradetox")
test_raw  = load_dataset("textdetox/multilingual_paradetox_test")
print("Train splits:", list(train_raw.keys()))

# ── 2. Tokenizer ───────────────────────────────────────────────────────
print("\nStep 2: Preprocessing...")
tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_NAME)

def make_preprocess_fn(lang_code):
    """
    正确用法：在调用 tokenizer 前设置 src_lang / tgt_lang 属性，
    labels 通过 text_target 参数传入（新版API），不使用 as_target_tokenizer
    """
    def preprocess(examples):
        tokenizer.src_lang = lang_code
        tokenizer.tgt_lang = lang_code  # 同语言去毒化

        encoded = tokenizer(
            examples["toxic_sentence"],
            text_target=examples["neutral_sentence"],
            max_length=MAX_LEN,
            truncation=True,
            padding=False,
        )
        return encoded
    return preprocess

# 构建训练集
train_datasets = []
for lang in LANGS:
    if lang not in train_raw:
        continue
    fn = make_preprocess_fn(LANG_CODES[lang])
    ds = train_raw[lang].map(
        fn,
        batched=True,
        remove_columns=["toxic_sentence", "neutral_sentence"],
        desc=f"Tokenizing train/{lang}",
    )
    train_datasets.append(ds)
    print(f"  train/{lang}: {len(ds)} examples, cols={ds.column_names}")

# 构建测试集
test_datasets = {}
for lang in LANGS:
    if lang not in test_raw:
        continue
    fn = make_preprocess_fn(LANG_CODES[lang])
    ds = test_raw[lang].map(
        fn,
        batched=True,
        remove_columns=["toxic_sentence", "neutral_sentence"],
        desc=f"Tokenizing test/{lang}",
    )
    test_datasets[lang] = ds

train_all = concatenate_datasets(train_datasets).shuffle(seed=SEED)
split     = train_all.train_test_split(test_size=0.1, seed=SEED)
train_ds  = split["train"]
val_ds    = split["test"]

print(f"\nFinal — Train: {len(train_ds)} | Val: {len(val_ds)}")
print(f"Columns: {train_ds.column_names}")

# ── 3. 模型 ────────────────────────────────────────────────────────────
print("\nStep 3: Loading mBART model...")
model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)
print(f"Model params: {model.num_parameters()/1e6:.0f}M")

# ── 4. 评估指标 ────────────────────────────────────────────────────────
chrf_metric = evaluate.load("chrf")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [[l.strip()] for l in decoded_labels]
    result = chrf_metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {"chrf": round(result["score"], 4)}

# ── 5. 训练参数 ────────────────────────────────────────────────────────
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=16,
    learning_rate=LR,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=True,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    predict_with_generate=True,
    generation_max_length=MAX_LEN,
    load_best_model_at_end=True,
    metric_for_best_model="chrf",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",
    seed=SEED,
    dataloader_num_workers=2,
)

# ── 6. Trainer ─────────────────────────────────────────────────────────
data_collator = DataCollatorForSeq2Seq(
    tokenizer, model=model,
    pad_to_multiple_of=8,
    label_pad_token_id=-100,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("\nStep 4: Starting training...")
trainer.train()

# ── 7. 逐语言测试集评估 ────────────────────────────────────────────────
print("\nStep 5: Per-language evaluation...")
results = {}
for lang, ds in test_datasets.items():
    forced_bos = tokenizer.lang_code_to_id[LANG_CODES[lang]]
    pred_output = trainer.predict(
        ds,
        max_new_tokens=MAX_LEN,
        forced_bos_token_id=forced_bos,
    )
    preds  = pred_output.predictions
    labels = pred_output.label_ids
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [[l.strip()] for l in decoded_labels]
    score = chrf_metric.compute(predictions=decoded_preds, references=decoded_labels)
    results[lang] = round(score["score"], 2)
    print(f"  [{lang.upper()}] chrF: {results[lang]}")

print("\n[Summary] Per-language chrF scores:")
for lang, score in results.items():
    print(f"  {lang}: {score}")
print(f"  Average: {np.mean(list(results.values())):.2f}")

# ── 8. 保存 ────────────────────────────────────────────────────────────
save_path = os.path.join(OUTPUT_DIR, "best_model")
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)
print(f"\nModel saved to: {save_path}")
print("=" * 60)
print("mBART training complete!")
