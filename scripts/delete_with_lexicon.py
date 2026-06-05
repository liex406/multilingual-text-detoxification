"""
用官方multilingual_toxic_lexicon重新实现Delete基线
字段: {'text': '毒性词'}
"""

import re, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import evaluate, warnings
warnings.filterwarnings("ignore")

DEVICE = "cuda"
STA_MODEL_PATH = "/root/autodl-tmp/outputs/xlmr_toxicity_classifier/best_model"
LANGS = ["en", "ru", "uk", "de", "es", "zh", "ar", "hi", "am"]

# ── 加载评估组件 ───────────────────────────────────────────────────────
print("Loading evaluation models...")
sta_tokenizer = AutoTokenizer.from_pretrained(STA_MODEL_PATH)
sta_model = AutoModelForSequenceClassification.from_pretrained(STA_MODEL_PATH)
sta_model.eval().to(DEVICE)
labse = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
chrf_metric = evaluate.load("chrf")
print("Done.")

def compute_sta(texts, batch_size=32):
    scores = []
    for i in range(0, len(texts), batch_size):
        enc = sta_tokenizer(
            texts[i:i+batch_size], return_tensors="pt",
            truncation=True, max_length=128, padding=True
        ).to(DEVICE)
        with torch.no_grad():
            logits = sta_model(**enc).logits
        scores.extend(torch.softmax(logits, dim=-1)[:, 0].cpu().numpy().tolist())
    return np.array(scores)

def compute_sim(preds, sources, batch_size=64):
    pe = labse.encode(preds,   batch_size=batch_size, show_progress_bar=False)
    se = labse.encode(sources, batch_size=batch_size, show_progress_bar=False)
    return np.array([cosine_similarity([p],[s])[0][0] for p,s in zip(pe,se)])

def compute_chrf(preds, refs):
    return np.array([
        chrf_metric.compute(predictions=[p], references=[[r]])["score"] / 100.0
        for p, r in zip(preds, refs)
    ])

def joint_score(preds, sources, refs):
    sta  = compute_sta(preds)
    sim  = compute_sim(preds, list(sources))
    chrf = compute_chrf(preds, list(refs))
    return {
        "STA":   float(np.mean(sta)),
        "SIM":   float(np.mean(sim)),
        "ChrF":  float(np.mean(chrf)),
        "Joint": float(np.mean(sta * sim * chrf)),
    }

# ── 构建每语言毒性词集合 ───────────────────────────────────────────────
print("\nBuilding toxic lexicons...")
lexicon_ds = load_dataset("textdetox/multilingual_toxic_lexicon")

# 语言代码对齐（词典用的是与paradetox相同的代码）
LEXICON_MAP = {
    "en": "en", "ru": "ru", "uk": "uk",
    "de": "de", "es": "es", "zh": "zh",
    "ar": "ar", "hi": "hi", "am": "am",
}

toxic_sets = {}
for lang in LANGS:
    lex_key = LEXICON_MAP.get(lang)
    if lex_key and lex_key in lexicon_ds:
        words = set(w.lower() for w in lexicon_ds[lex_key]["text"] if w)
        toxic_sets[lang] = words
        print(f"  [{lang.upper()}] {len(words)} toxic words loaded")
    else:
        toxic_sets[lang] = set()
        print(f"  [{lang.upper()}] No lexicon found, using empty set")

# ── 词典Delete函数 ────────────────────────────────────────────────────
def lexicon_delete(sentences, lang):
    """
    删除策略：
    - 对于空格分词语言（EN/RU/UK/DE/ES/AR/HI/AM）：按空格分词后逐词匹配
    - 对于中文（ZH）：逐字符匹配
    """
    toxic_words = toxic_sets[lang]
    results = []

    for sent in sentences:
        if lang == "zh":
            # 中文逐字符过滤
            cleaned = "".join(
                ch for ch in sent
                if ch not in toxic_words and ch.lower() not in toxic_words
            )
        else:
            # 空格分词过滤
            words = sent.split()
            cleaned_words = []
            for w in words:
                # 去标点后匹配
                core = re.sub(r"[^\w]", "", w).lower()
                if core not in toxic_words and w.lower() not in toxic_words:
                    cleaned_words.append(w)
            cleaned = " ".join(cleaned_words)

        # 若删空则保留原句（避免空字符串导致评估崩溃）
        results.append(cleaned.strip() if cleaned.strip() else sent)

    return results

# ── 逐语言评估 ────────────────────────────────────────────────────────
print("\nLoading test data and evaluating...")
test_raw = load_dataset("textdetox/multilingual_paradetox_test")

delete_results = {}
paper_delete = {
    "en": 0.447, "ru": 0.255, "uk": 0.328,
    "de": 0.362, "es": 0.319, "zh": 0.175,
    "ar": 0.456, "hi": 0.105, "am": 0.270,
}

print(f"\n{'Lang':<6} {'#Toxic':>7} {'STA':>6} {'SIM':>6} {'ChrF':>6} "
      f"{'Joint':>7} {'Paper':>7} {'Diff':>7}")
print("-" * 60)

for lang in LANGS:
    if lang not in test_raw:
        continue
    ds     = test_raw[lang]
    toxic  = list(ds["toxic_sentence"])
    refs   = list(ds["neutral_sentence"])

    preds  = lexicon_delete(toxic, lang)

    # 统计实际删除词数
    n_changed = sum(1 for o, p in zip(toxic, preds) if o != p)

    scores = joint_score(preds, toxic, refs)
    delete_results[lang] = scores

    diff = scores["Joint"] - paper_delete[lang]
    print(f"{lang.upper():<6} {n_changed:>7} "
          f"{scores['STA']:>6.3f} {scores['SIM']:>6.3f} "
          f"{scores['ChrF']:>6.3f} {scores['Joint']:>7.3f} "
          f"{paper_delete[lang]:>7.3f} {diff:>+7.3f}")

# ── 汇总 ──────────────────────────────────────────────────────────────
avg_ours  = np.mean([delete_results[l]["Joint"] for l in LANGS if l in delete_results])
avg_paper = np.mean(list(paper_delete.values()))

print("-" * 60)
print(f"{'AVG':<6} {'':>7} {'':>6} {'':>6} {'':>6} "
      f"{avg_ours:>7.3f} {avg_paper:>7.3f} {avg_ours-avg_paper:>+7.3f}")

# ── 最终完整对比表 ────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("FINAL COMPLETE COMPARISON — All Methods (Joint Score ↑)")
print("=" * 80)

mbart_ours  = {"en":0.476,"ru":0.398,"uk":0.520,"de":0.407,
               "es":0.432,"zh":0.091,"ar":0.459,"hi":0.186,"am":0.003}
mbart_paper = {"en":0.339,"ru":0.321,"uk":0.345,"de":0.409,
               "es":0.289,"zh":0.068,"ar":0.397,"hi":0.171,"am":0.204}
dup_ours    = {"en":0.047,"ru":0.045,"uk":0.024,"de":0.201,
               "es":0.213,"zh":0.082,"ar":0.263,"hi":0.031,"am":0.237}
dup_paper   = {"en":0.061,"ru":0.048,"uk":0.032,"de":0.287,
               "es":0.090,"zh":0.069,"ar":0.294,"hi":0.035,"am":0.217}

header = f"{'Method':<26} " + " ".join(f"{l.upper():>6}" for l in LANGS) + f"  {'AVG':>6}"
print(header)
print("-" * 80)

rows = [
    ("Duplicate  [Paper]", dup_paper),
    ("Duplicate  [Ours] ", dup_ours),
    ("Delete     [Paper]", paper_delete),
    ("Delete     [Ours] ", {l: delete_results[l]["Joint"] for l in LANGS if l in delete_results}),
    ("mBART      [Paper]", mbart_paper),
    ("mBART      [Ours] ", mbart_ours),
]

for label, vals in rows:
    v = [vals.get(l, 0) for l in LANGS]
    avg = np.mean(v)
    print(f"{label:<26} " + " ".join(f"{x:>6.3f}" for x in v) + f"  {avg:>6.3f}")
    if "mBART      [Paper]" in label:
        print("-" * 80)

print("=" * 80)
print("\nAll baselines complete!")
