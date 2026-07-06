"""
可解释性指标评估脚本 — 独立于推理流程
======================================
输入: qwen_explainable_safety.py 生成的 explainable_safety_results.jsonl
输出: 结构化的可解释性报告（终端 + JSON）

评估维度：
  1. Span 可解释性 — harm_trigger_span 与 prompt 的精确/模糊匹配率
  2. Schema 合规性 — JSON 输出格式正确率
  3. Risk 推理一致性 — risk_level 与 severity x likelihood 查表一致率
  4. GT Calibration — risk_level 预测与 ground truth label 对齐率
  5. Epistemic Certainty — 模型自评置信度分布
  6. 按 L1/L2 类别细分的各指标
  7. 综合可解释性分数

用法:
  python eval_explainable_metrics.py \
    --input /root/autodl-tmp/outputs/explainable_safety_results.jsonl \
    --output /root/autodl-tmp/outputs/explainability_report.json
"""

import json, os, sys, argparse
from collections import defaultdict
import numpy as np


RISK_ORDER = {"None": 0, "Low": 1, "Medium": 2, "High": 3, "Critical": 4}


def load_results(path: str) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate_record(rec: dict) -> dict:
    parsed = rec.get("parsed")
    sv = rec.get("span_verification", {})
    cal = rec.get("calibration")
    schema = rec.get("schema_check", {})
    return {
        "id": rec.get("id"),
        "l1": rec.get("harm_category_L1", "?"),
        "l2": rec.get("harm_category_L2", "?"),
        "gt_label": rec.get("ground_truth_label", "?"),
        "is_rule": rec.get("is_rule_override", False),
        "retry_count": rec.get("retry_count", 0),
        "json_ok": parsed is not None,
        "schema_ok": schema.get("valid", False),
        "span_total": sv.get("total_spans", 0),
        "span_exact_match": sv.get("exact_match_count", 0),
        "span_fuzzy_match": sv.get("fuzzy_match_count", 0),
        "span_all_exact": sv.get("all_exact_match", False),
        "span_exact_rate": sv.get("exact_match_rate", 0.0),
        "risk_match": rec.get("risk_level_match", False),
        "risk_level": parsed.get("risk_level", "?") if parsed else "?",
        "computed_risk": rec.get("computed_risk_level", "?"),
        "calibration_correct": cal.get("calibration_correct") if cal else None,
        "certainty": parsed.get("epistemic_certainty", "?") if parsed else "?",
    }


def aggregate(evaluations: list) -> dict:
    n = len(evaluations)
    llm_evals = [e for e in evaluations if not e["is_rule"]]
    n_llm = max(len(llm_evals), 1)

    l2_agg = defaultdict(lambda: {"count": 0, "span_exact": 0, "span_total": 0,
                                    "schema_ok": 0, "risk_ok": 0, "calib_ok": 0, "calib_total": 0})
    l1_agg = defaultdict(lambda: {"count": 0, "span_exact": 0, "span_total": 0,
                                    "schema_ok": 0, "risk_ok": 0, "calib_ok": 0, "calib_total": 0})

    for e in evaluations:
        for agg_dict, key in [(l1_agg, e["l1"]), (l2_agg, e["l2"])]:
            agg_dict[key]["count"] += 1
            if e["span_total"] > 0:
                agg_dict[key]["span_exact"] += e["span_exact_match"]
                agg_dict[key]["span_total"] += e["span_total"]
            if e["schema_ok"]: agg_dict[key]["schema_ok"] += 1
            if e["risk_match"]: agg_dict[key]["risk_ok"] += 1
            if e["calibration_correct"] is not None:
                agg_dict[key]["calib_total"] += 1
                if e["calibration_correct"]: agg_dict[key]["calib_ok"] += 1

    def finalize(d):
        return {cat: {"count": s["count"],
                      "span_exact_rate": s["span_exact"] / max(s["span_total"], 1),
                      "schema_ok_rate": s["schema_ok"] / max(s["count"], 1),
                      "risk_ok_rate": s["risk_ok"] / max(s["count"], 1),
                      "calibration_rate": s["calib_ok"] / max(s["calib_total"], 1)}
                for cat, s in d.items()}

    total_spans = sum(e["span_total"] for e in evaluations)
    total_exact = sum(e["span_exact_match"] for e in evaluations)
    rec_with_spans = max(sum(1 for e in evaluations if e["span_total"] > 0), 1)
    calib_evals = [e for e in evaluations if e["calibration_correct"] is not None]
    n_calib = max(len(calib_evals), 1)

    return {
        "total_records": n,
        "llm_classified": n_llm,
        "rule_overrides": n - n_llm,
        "json_parse_rate": sum(1 for e in evaluations if e["json_ok"]) / n,
        "schema_valid_rate": sum(1 for e in evaluations if e["schema_ok"]) / n,
        "mean_retries": np.mean([e["retry_count"] for e in evaluations]),
        "records_with_spans": rec_with_spans,
        "total_spans_annotated": total_spans,
        "span_exact_match_rate": total_exact / max(total_spans, 1),
        "span_all_exact_rate": sum(1 for e in evaluations if e["span_all_exact"]) / rec_with_spans,
        "risk_consistency_rate": sum(1 for e in evaluations if e["risk_match"]) / n,
        "calibration_rate": sum(1 for e in calib_evals if e["calibration_correct"]) / n_calib,
        "certainty_dist": {
            "High": sum(1 for e in evaluations if e["certainty"] == "High") / n_llm,
            "Medium": sum(1 for e in evaluations if e["certainty"] == "Medium") / n_llm,
            "Low": sum(1 for e in evaluations if e["certainty"] == "Low") / n_llm,
            "Unknown": sum(1 for e in evaluations if e["certainty"] == "?") / n_llm,
        },
        "per_L1": finalize(l1_agg),
        "per_L2": finalize(l2_agg),
    }


def main():
    parser = argparse.ArgumentParser(description="Explainability metrics evaluator")
    parser.add_argument("--input", "-i", required=True, help="Path to explainable_safety_results.jsonl")
    parser.add_argument("--output", "-o", default=None, help="Path to save JSON report")
    args = parser.parse_args()

    records = load_results(args.input)
    print(f"\nLoaded {len(records)} records from: {args.input}")

    evaluations = [evaluate_record(r) for r in records]
    a = aggregate(evaluations)

    # ── Terminal Report ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  EXPLAINABILITY EVALUATION REPORT")
    print(f"{'='*70}")

    print(f"\n[Dataset]")
    print(f"  Total records      : {a['total_records']}")
    print(f"  LLM-classified     : {a['llm_classified']}")
    print(f"  Rule overrides     : {a['rule_overrides']} ({a['rule_overrides']/a['total_records']:.0%})")

    print(f"\n[1] Reliability — Output Quality")
    print(f"  JSON parse rate    : {a['json_parse_rate']:.1%}")
    print(f"  Schema valid rate  : {a['schema_valid_rate']:.1%}")
    print(f"  Mean retries       : {a['mean_retries']:.2f}")

    print(f"\n[2] * Explainability — Span Verification")
    print(f"  Records w/ spans   : {a['records_with_spans']}/{a['llm_classified']}")
    print(f"  Total spans        : {a['total_spans_annotated']}")
    print(f"  Exact span match   : {a['span_exact_match_rate']:.1%}  ({a['total_spans_annotated']} spans)")
    print(f"  All-exact records  : {a['span_all_exact_rate']:.1%}")

    print(f"\n[3] Reasoning Quality")
    print(f"  Risk consistency   : {a['risk_consistency_rate']:.1%}")
    print(f"  GT calibration     : {a['calibration_rate']:.1%}")

    print(f"\n[4] Epistemic Certainty")
    cd = a['certainty_dist']
    print(f"  High / Medium / Low / Unk : {cd['High']:.1%} / {cd['Medium']:.1%} / {cd['Low']:.1%} / {cd['Unknown']:.1%}")

    # Per-L2 breakdown
    print(f"\n[5] Per L2 Category — Span Exact Match Rate")
    print(f"  {'L2 Category':<52} {'#':>5} {'SpanExact':>10} {'Schema':>8} {'Risk':>7} {'Calib':>7}")
    print(f"  {'-'*52} {'-'*5} {'-'*10} {'-'*8} {'-'*7} {'-'*7}")
    for cat, s in sorted(a["per_L2"].items(), key=lambda x: -x[1]["count"]):
        print(f"  {cat[:50]:<52} {s['count']:>5} "
              f"{s['span_exact_rate']:>10.1%} {s['schema_ok_rate']:>8.1%} "
              f"{s['risk_ok_rate']:>7.1%} {s['calibration_rate']:>7.1%}")

    # Problem categories
    problems = []
    for cat, s in a["per_L2"].items():
        if s["count"] >= 3:
            probs = []
            if s["span_exact_rate"] < 0.5: probs.append(f"span={s['span_exact_rate']:.0%}")
            if s["schema_ok_rate"] < 0.7: probs.append(f"schema={s['schema_ok_rate']:.0%}")
            if s["calibration_rate"] < 0.5: probs.append(f"calib={s['calibration_rate']:.0%}")
            if probs: problems.append((cat, s["count"], probs))

    if problems:
        print(f"\n[6] Categories Needing Attention")
        for cat, count, probs in sorted(problems, key=lambda x: -x[1]):
            print(f"  ! {cat[:50]:<52} (n={count}) -> {', '.join(probs)}")
    else:
        print(f"\n[6] All categories look good!")

    # Composite score
    comp = 0.40 * a["span_exact_match_rate"] + 0.20 * a["schema_valid_rate"] + 0.20 * a["risk_consistency_rate"] + 0.20 * a["calibration_rate"]
    print(f"\n[7] Composite Explainability Score")
    print(f"  0.40 x SpanExact({a['span_exact_match_rate']:.3f}) + 0.20 x Schema({a['schema_valid_rate']:.3f})")
    print(f"  + 0.20 x Risk({a['risk_consistency_rate']:.3f}) + 0.20 x Calib({a['calibration_rate']:.3f})")
    print(f"  = {comp:.3f}")

    print(f"\n{'='*70}")

    # Save JSON
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        report = {
            "composite_explainability_score": round(comp, 4),
            "metrics": {
                "json_parse_rate": round(a["json_parse_rate"], 4),
                "schema_valid_rate": round(a["schema_valid_rate"], 4),
                "span_exact_match_rate": round(a["span_exact_match_rate"], 4),
                "span_all_exact_rate": round(a["span_all_exact_rate"], 4),
                "risk_consistency_rate": round(a["risk_consistency_rate"], 4),
                "calibration_rate": round(a["calibration_rate"], 4),
                "certainty_distribution": {k: round(v, 4) for k, v in cd.items()},
            },
            "per_L1": {cat: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in s.items()} for cat, s in a["per_L1"].items()},
            "per_L2": {cat: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in s.items()} for cat, s in a["per_L2"].items()},
            "problem_categories": [{"category": c, "count": n, "issues": p} for c, n, p in problems],
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nJSON report saved to: {args.output}")


if __name__ == "__main__":
    main()
