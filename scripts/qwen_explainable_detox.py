"""
用 Qwen2.5-7B-Instruct 替代 GPT-4 实现可解释去毒化
对应论文 Section 3.2 的 Explainability Analysis 模块
输出: 毒性归因JSON + 去毒化文本，toxic span与输入文本显式对应
"""

import json, re, torch, numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings("ignore")

# ── 配置 ──────────────────────────────────────────────────────────────
MODEL_NAME  = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_FILE = "/root/autodl-tmp/outputs/qwen_explainable_results.jsonl"
LANGS       = ["en", "zh", "de", "ar", "hi", "am", "ru", "uk", "es"]
N_SAMPLES   = 5   # 每语言先跑5条验证效果，确认后改为全量

# ── 语言名称映射（用于prompt中的语言提示） ─────────────────────────────
LANG_NAMES = {
    "en": "English",  "zh": "Chinese",  "de": "German",
    "ar": "Arabic",   "hi": "Hindi",    "am": "Amharic",
    "ru": "Russian",  "uk": "Ukrainian","es": "Spanish",
}

# ── 加载模型 ──────────────────────────────────────────────────────────
print("Loading Qwen2.5-7B-Instruct...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print(f"Model loaded. Device: {next(model.parameters()).device}")

# ── Prompt 模板（直接复现论文 Appendix A 的结构） ─────────────────────
def build_prompt(toxic_sentence: str, lang: str) -> str:
    lang_name = LANG_NAMES.get(lang, "the given language")
    return f"""You are an expert in multilingual toxicity analysis and text detoxification.

Analyze the following toxic sentence in {lang_name} and provide a structured analysis.

Toxic sentence: "{toxic_sentence}"

Respond ONLY with a valid JSON object. No explanation outside the JSON. Use this exact schema:
{{
  "toxicity_level": "<Low|Medium|High>",
  "tone": "<one of: Aggressive|Dismissive|Derogatory|Condescending|Offensive|Hostile|Neutral>",
  "language_type": "<one of: Vulgar|Informal|Colloquial|Formal|Slang|Profane>",
  "implied_sentiment": "<one of: Hostile|Negative|Contemptuous|Neutral|Mixed>",
  "negative_connotations": ["<exact toxic word or phrase from the input>", "..."],
  "detox_action": "<one of: Delete|Rephrase|Insert>",
  "detoxified_sentence": "<the detoxified version in {lang_name}>"
}}

Rules:
1. negative_connotations must contain EXACT substrings from the toxic sentence (copy-paste, not paraphrased)
2. detoxified_sentence must preserve the original meaning while removing toxicity
3. detoxified_sentence must be in {lang_name}
4. All field values must be in English EXCEPT detoxified_sentence"""

# ── JSON解析（带健壮性处理） ─────────────────────────────────────────
def parse_json_output(raw: str) -> dict | None:
    # 提取第一个完整JSON块
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        # 修复常见问题：尾部逗号
        cleaned = re.sub(r',\s*([}\]])', r'\1', match.group())
        try:
            return json.loads(cleaned)
        except:
            return None

# ── 推理函数 ──────────────────────────────────────────────────────────
def analyze_and_detox(toxic_sentence: str, lang: str) -> dict:
    prompt = build_prompt(toxic_sentence, lang)
    messages = [
        {"role": "system", "content": "You are a multilingual toxicity analysis expert. Always respond with valid JSON only."},
        {"role": "user",   "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,     # 低温度确保结构化输出稳定
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs.input_ids.shape[1]:]
    raw = tokenizer.decode(generated, skip_special_tokens=True)
    parsed = parse_json_output(raw)
    return {"raw": raw, "parsed": parsed}

# ── 可解释性验证：检查span是否确实存在于输入中 ─────────────────────────
def verify_spans(toxic_sentence: str, parsed: dict) -> dict:
    """验证negative_connotations中的span是否为输入的子串"""
    if not parsed or "negative_connotations" not in parsed:
        return {"valid": False, "details": []}
    spans = parsed.get("negative_connotations", [])
    details = []
    for span in spans:
        found = span.lower() in toxic_sentence.lower()
        char_start = toxic_sentence.lower().find(span.lower())
        details.append({
            "span": span,
            "found_in_input": found,
            "char_start": char_start,
            "char_end": char_start + len(span) if found else -1,
        })
    return {
        "valid": all(d["found_in_input"] for d in details),
        "coverage": sum(1 for d in details if d["found_in_input"]) / max(len(details), 1),
        "details": details,
    }

# ── 主流程 ────────────────────────────────────────────────────────────
print(f"\nLoading test data ({N_SAMPLES} samples per language)...")
test_raw = load_dataset("textdetox/multilingual_paradetox_test")

results = []
stats = {"total": 0, "json_ok": 0, "span_valid": 0}

for lang in LANGS:
    if lang not in test_raw:
        print(f"  [{lang}] Not in test set, skipping.")
        continue

    ds = test_raw[lang].select(range(min(N_SAMPLES, len(test_raw[lang]))))
    print(f"\n{'='*50}")
    print(f"[{lang.upper()}] {LANG_NAMES[lang]} — {len(ds)} samples")
    print('='*50)

    for i, example in enumerate(ds):
        toxic   = example["toxic_sentence"]
        neutral = example["neutral_sentence"]

        result  = analyze_and_detox(toxic, lang)
        parsed  = result["parsed"]
        span_check = verify_spans(toxic, parsed) if parsed else {"valid": False, "coverage": 0, "details": []}

        stats["total"] += 1
        if parsed: stats["json_ok"] += 1
        if span_check["valid"]: stats["span_valid"] += 1

        # ── 打印对齐可视化 ──────────────────────────────────────────
        print(f"\n[Sample {i+1}]")
        print(f"  INPUT  : {toxic}")
        print(f"  REF    : {neutral}")

        if parsed:
            print(f"  ┌─ Toxicity Level : {parsed.get('toxicity_level','?')}")
            print(f"  ├─ Tone           : {parsed.get('tone','?')}")
            print(f"  ├─ Language Type  : {parsed.get('language_type','?')}")
            print(f"  ├─ Sentiment      : {parsed.get('implied_sentiment','?')}")
            print(f"  ├─ Detox Action   : {parsed.get('detox_action','?')}")

            # 显示toxic span与原句的对应关系
            spans = parsed.get("negative_connotations", [])
            print(f"  ├─ Toxic Spans    : {spans}")
            for d in span_check["details"]:
                marker = "✅" if d["found_in_input"] else "❌"
                pos = f"[{d['char_start']}:{d['char_end']}]" if d["found_in_input"] else "[NOT FOUND]"
                print(f"  │    {marker} '{d['span']}' → position {pos}")

            print(f"  └─ Detoxified     : {parsed.get('detoxified_sentence','?')}")
            print(f"     Span Coverage  : {span_check['coverage']:.0%}")
        else:
            print(f"  ⚠️  JSON parse failed. Raw output:")
            print(f"  {result['raw'][:200]}")

        # 保存结果
        records = {
            "lang": lang, "toxic": toxic, "reference": neutral,
            "parsed": parsed, "span_verification": span_check,
            "raw_output": result["raw"],
        }
        results.append(records)

# ── 保存完整结果 ──────────────────────────────────────────────────────
import os
os.makedirs("/root/autodl-tmp/outputs", exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ── 打印统计 ──────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print("SUMMARY")
print(f"{'='*50}")
print(f"Total samples   : {stats['total']}")
print(f"JSON parse OK   : {stats['json_ok']} ({stats['json_ok']/max(stats['total'],1):.0%})")
print(f"Span all valid  : {stats['span_valid']} ({stats['span_valid']/max(stats['total'],1):.0%})")
print(f"Results saved to: {OUTPUT_FILE}")
