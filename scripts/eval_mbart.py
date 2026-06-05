"""
mBART 逐语言评估（修复AM问题 + 生成完整结果表）
"""
import numpy as np
import torch
from datasets import load_dataset
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import evaluate

MODEL_PATH = "/root/autodl-tmp/outputs/mbart_detox/best_model"
MAX_TGT_LEN = 128

# ── 先探测支持的语言代码 ────────────────────────────────────────────────
tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_PATH)
supported = set(tokenizer.lang_code_to_id.keys())
print("Supported lang codes:", sorted(supported))

# ── 语言代码映射（am用回退策略） ──────────────────────────────────────
LANG_CODES = {
    "en": "en_XX", "ru": "ru_RU", "uk": "uk_UA",
    "de": "de_DE", "es": "es_XX", "zh": "zh_CN",
    "ar": "ar_AR", "hi": "hi_IN",
    # AM：mBART-50不支持Amharic，用英语作为回退解码
    "am": "en_XX",
}

model = MBartForConditionalGeneration.from_pretrained(MODEL_PATH)
model.eval()
model.to("cuda")

test_raw  = load_dataset("textdetox/multilingual_paradetox_test")
chrf_metric = evaluate.load("chrf")

# 已完成的结果（直接从日志读取）
completed = {
    "en": 72.84, "ru": 71.18, "uk": 78.08,
    "de": 82.17, "es": 63.96, "zh": 66.11,
    "ar": 81.05, "hi": 71.36,
}

# ── 只跑AM ─────────────────────────────────────────────────────────────
lang = "am"
print(f"\nEvaluating [{lang.upper()}]...")

tokenizer.src_lang = LANG_CODES[lang]
tgt_lang_code = LANG_CODES[lang]  # 回退到en_XX

ds = test_raw[lang]
all_preds, all_refs = [], []

batch_size = 16
for i in range(0, len(ds), batch_size):
    batch = ds[i : i + batch_size]
    inputs = tokenizer(
        batch["toxic_sentence"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    ).to("cuda")

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.lang_code_to_id[tgt_lang_code],
            max_new_tokens=MAX_TGT_LEN,
            num_beams=5,
        )

    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    all_preds.extend([p.strip() for p in decoded])
    all_refs.extend([[r.strip()] for r in batch["neutral_sentence"]])

score = chrf_metric.compute(predictions=all_preds, references=all_refs)
completed[lang] = round(score["score"], 2)
print(f"  [AM] chrF: {completed[lang]}")

# ── 打印完整结果表 ──────────────────────────────────────────────────────
LANGS_ORDER = ["en", "ru", "uk", "de", "es", "zh", "ar", "hi", "am"]

print("\n" + "=" * 50)
print("mBART-mParaDetox — ChrF Results")
print("=" * 50)
print(f"{'Lang':<8} {'Our chrF':>10}")
print("-" * 20)
for lang in LANGS_ORDER:
    print(f"{lang.upper():<8} {completed[lang]:>10.2f}")
avg = np.mean([completed[l] for l in LANGS_ORDER])
print("-" * 20)
print(f"{'AVG':<8} {avg:>10.2f}")
print("=" * 50)
