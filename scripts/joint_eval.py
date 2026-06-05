"""
完整Joint Score评估
J = mean(STA · SIM · ChrF) across all test sentences
对应论文Table中所有方法的评估框架
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    MBartForConditionalGeneration, MBart50TokenizerFast,
)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import evaluate
import warnings
warnings.filterwarnings("ignore")

# ── 路径配置 ──────────────────────────────────────────────────────────
STA_MODEL_PATH   = "/root/autodl-tmp/outputs/xlmr_toxicity_classifier/best_model"
MBART_MODEL_PATH = "/root/autodl-tmp/outputs/mbart_detox/best_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LANG_CODES = {
    "en": "en_XX", "ru": "ru_RU", "uk": "uk_UA",
    "de": "de_DE", "es": "es_XX", "zh": "zh_CN",
    "ar": "ar_AR", "hi": "hi_IN", "am": "en_XX",  # AM回退
}
LANGS = ["en", "ru", "uk", "de", "es", "zh", "ar", "hi", "am"]

# ── 1. 加载所有模型 ────────────────────────────────────────────────────
print("=" * 60)
print("Loading models...")

# STA分类器
sta_tokenizer = AutoTokenizer.from_pretrained(STA_MODEL_PATH)
sta_model = AutoModelForSequenceClassification.from_pretrained(STA_MODEL_PATH)
sta_model.eval().to(DEVICE)
print("  ✓ STA classifier (XLM-R)")

# LaBSE语义相似度
labse = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
print("  ✓ LaBSE similarity model")

# mBART去毒化模型
mbart_tokenizer = MBart50TokenizerFast.from_pretrained(MBART_MODEL_PATH)
mbart_model = MBartForConditionalGeneration.from_pretrained(MBART_MODEL_PATH)
mbart_model.eval().to(DEVICE)
print("  ✓ mBART detoxification model")

# chrF指标
chrf_metric = evaluate.load("chrf")
print("  ✓ chrF metric")

# ── 2. 加载测试数据 ────────────────────────────────────────────────────
print("\nLoading test data...")
test_raw = load_dataset("textdetox/multilingual_paradetox_test")

# ── 3. 核心评估函数 ────────────────────────────────────────────────────
def compute_sta(texts, batch_size=32):
    """STA: 输出被判为neutral(label=0)的概率"""
    all_scores = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = sta_tokenizer(
            batch, return_tensors="pt",
            truncation=True, max_length=128, padding=True
        ).to(DEVICE)
        with torch.no_grad():
            logits = sta_model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        # label 0 = neutral → 去毒化成功的概率
        neutral_prob = probs[:, 0].cpu().numpy()
        all_scores.extend(neutral_prob.tolist())
    return np.array(all_scores)

def compute_sim(preds, sources, batch_size=64):
    """SIM: LaBSE余弦相似度（pred vs source toxic sentence）"""
    pred_emb   = labse.encode(preds,   batch_size=batch_size, show_progress_bar=False)
    source_emb = labse.encode(sources, batch_size=batch_size, show_progress_bar=False)
    sims = [
        cosine_similarity([p], [s])[0][0]
        for p, s in zip(pred_emb, source_emb)
    ]
    return np.array(sims)

def compute_chrf_per_sentence(preds, refs):
    """chrF逐句计算（用于Joint Score的逐句乘积）"""
    scores = []
    for p, r in zip(preds, refs):
        s = chrf_metric.compute(predictions=[p], references=[[r]])
        scores.append(s["score"] / 100.0)  # 归一化到[0,1]
    return np.array(scores)

def generate_detox(toxic_sentences, lang, batch_size=16):
    """用mBART生成去毒化句子"""
    mbart_tokenizer.src_lang = LANG_CODES[lang]
    forced_bos = mbart_tokenizer.lang_code_to_id[LANG_CODES[lang]]
    all_preds = []

    for i in range(0, len(toxic_sentences), batch_size):
        batch = toxic_sentences[i:i+batch_size]
        inputs = mbart_tokenizer(
            batch, return_tensors="pt",
            padding=True, truncation=True, max_length=128
        ).to(DEVICE)
        with torch.no_grad():
            generated = mbart_model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_new_tokens=128,
                num_beams=4,
            )
        decoded = mbart_tokenizer.batch_decode(generated, skip_special_tokens=True)
        all_preds.extend([d.strip() for d in decoded])
    return all_preds

def baseline_delete(toxic_sentences, lang):
    """Delete基线：直接返回原句（论文中Duplicate基线）"""
    return [s for s in toxic_sentences]

# ── 4. 逐语言评估 ─────────────────────────────────────────────────────
print("\nStarting per-language evaluation...")
print("=" * 60)

results = {}

for lang in LANGS:
    if lang not in test_raw:
        print(f"[{lang.upper()}] Not in test set, skipping.")
        continue

    ds = test_raw[lang]
    toxic_sents  = ds["toxic_sentence"]
    neutral_refs = ds["neutral_sentence"]
    n = len(toxic_sents)
    print(f"\n[{lang.upper()}] n={n} sentences")

    # 生成mBART预测
    print(f"  Generating detoxified outputs...")
    mbart_preds = generate_detox(toxic_sents, lang)

    # 三个分量
    print(f"  Computing STA...")
    sta_scores = compute_sta(mbart_preds)

    print(f"  Computing SIM...")
    sim_scores = compute_sim(mbart_preds, list(toxic_sents))

    print(f"  Computing ChrF...")
    chrf_scores = compute_chrf_per_sentence(mbart_preds, list(neutral_refs))

    # Joint Score = mean(STA · SIM · ChrF)
    joint_per_sent = sta_scores * sim_scores * chrf_scores
    joint = float(np.mean(joint_per_sent))

    results[lang] = {
        "STA":   float(np.mean(sta_scores)),
        "SIM":   float(np.mean(sim_scores)),
        "ChrF":  float(np.mean(chrf_scores)),
        "Joint": joint,
    }

    print(f"  STA={results[lang]['STA']:.3f} | "
          f"SIM={results[lang]['SIM']:.3f} | "
          f"ChrF={results[lang]['ChrF']:.3f} | "
          f"Joint={results[lang]['Joint']:.3f}")

# ── 5. 汇总结果表 ─────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("FINAL RESULTS — mBART-mParaDetox (Our Reproduction)")
print("=" * 75)
header = f"{'Lang':<6} {'STA':>6} {'SIM':>6} {'ChrF':>6} {'Joint':>7}"
print(header)
print("-" * 35)

joint_list = []
for lang in LANGS:
    if lang not in results:
        continue
    r = results[lang]
    joint_list.append(r["Joint"])
    print(f"{lang.upper():<6} {r['STA']:>6.3f} {r['SIM']:>6.3f} "
          f"{r['ChrF']:>6.3f} {r['Joint']:>7.3f}")

print("-" * 35)
print(f"{'AVG':<6} {'':>6} {'':>6} {'':>6} {np.mean(joint_list):>7.3f}")
print("=" * 75)

# ── 6. 与论文对比 ──────────────────────────────────────────────────────
paper = {
    "en": 0.339, "ru": 0.321, "uk": 0.345,
    "de": 0.409, "es": 0.289, "zh": 0.068,
    "ar": 0.397, "hi": 0.171, "am": 0.204,
}
print("\nComparison with paper (mBART-mParaDetox):")
print(f"{'Lang':<6} {'Paper':>8} {'Ours':>8} {'Diff':>8}")
print("-" * 30)
for lang in LANGS:
    if lang not in results:
        continue
    ours  = results[lang]["Joint"]
    paper_val = paper.get(lang, 0)
    diff  = ours - paper_val
    print(f"{lang.upper():<6} {paper_val:>8.3f} {ours:>8.3f} {diff:>+8.3f}")

avg_ours  = np.mean([results[l]["Joint"] for l in LANGS if l in results])
avg_paper = np.mean(list(paper.values()))
print("-" * 30)
print(f"{'AVG':<6} {avg_paper:>8.3f} {avg_ours:>8.3f} {avg_ours-avg_paper:>+8.3f}")
