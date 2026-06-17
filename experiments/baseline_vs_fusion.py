# -*- coding: utf-8 -*-
"""对比实验：单向量 vs 多路查询融合 vs 不同权重配置。

结果写入 output/experiments.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import load_qrels, run_evaluation
from src.retriever import retrieve

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VECTORS_PATH = DATA_DIR / "vectors.npy"
META_PATH = DATA_DIR / "meta.json"
QUERIES_PATH = DATA_DIR / "queries.json"
QRELS_PATH = DATA_DIR / "qrels.json"
RULES_PATH = DATA_DIR / "vector_matcher_rules.json"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def load_queries():
    with QUERIES_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        return {item["query_id"]: item["query_text"] for item in raw}
    raise ValueError("Unknown queries format")


def run_experiment(name, **retrieve_kwargs):
    """运行一组检索实验并返回评估结果。"""
    queries = load_queries()
    qrels = load_qrels(QRELS_PATH)

    retrieved = {}
    for qid, text in queries.items():
        results = retrieve(
            query=text,
            vectors_path=VECTORS_PATH,
            meta_path=META_PATH,
            top_k=10,
            **retrieve_kwargs,
        )
        retrieved[qid] = [r["category_id"] for r in results]

    return run_evaluation(queries, qrels, retrieved, k=5)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = []

    # Experiment 1: Single-vector baseline (no fusion)
    print("Running: single-vector baseline...")
    r1 = run_experiment(
        name="single_vector",
        enable_query_fusion=False,
    )
    experiments.append({
        "id": "single_vector",
        "name": "单向量 Baseline",
        "config": {"query_fusion": False},
        "recall@5": r1["recall@5"],
        "mrr": r1["mrr"],
        "ndcg@5": r1["ndcg@5"],
    })
    print(f"  Recall@5={r1['recall@5']:.4f}, MRR={r1['mrr']:.4f}, NDCG@5={r1['ndcg@5']:.4f}")

    # Experiment 2: Query fusion (default weights)
    print("Running: query fusion (default weights)...")
    r2 = run_experiment(
        name="fusion_default",
        enable_query_fusion=True,
        rules_path=RULES_PATH,
        raw_weight=0.2, keyword_weight=0.5, industry_weight=0.3,
    )
    experiments.append({
        "id": "fusion_default",
        "name": "查询融合 (raw=0.2, kw=0.5, ind=0.3)",
        "config": {"query_fusion": True, "raw_weight": 0.2, "keyword_weight": 0.5, "industry_weight": 0.3},
        "recall@5": r2["recall@5"],
        "mrr": r2["mrr"],
        "ndcg@5": r2["ndcg@5"],
    })
    print(f"  Recall@5={r2['recall@5']:.4f}, MRR={r2['mrr']:.4f}, NDCG@5={r2['ndcg@5']:.4f}")

    # Experiment 3: Query fusion (raw-heavy)
    print("Running: query fusion (raw-heavy)...")
    r3 = run_experiment(
        name="fusion_raw_heavy",
        enable_query_fusion=True,
        rules_path=RULES_PATH,
        raw_weight=0.7, keyword_weight=0.2, industry_weight=0.1,
    )
    experiments.append({
        "id": "fusion_raw_heavy",
        "name": "查询融合 (raw=0.7, kw=0.2, ind=0.1)",
        "config": {"query_fusion": True, "raw_weight": 0.7, "keyword_weight": 0.2, "industry_weight": 0.1},
        "recall@5": r3["recall@5"],
        "mrr": r3["mrr"],
        "ndcg@5": r3["ndcg@5"],
    })
    print(f"  Recall@5={r3['recall@5']:.4f}, MRR={r3['mrr']:.4f}, NDCG@5={r3['ndcg@5']:.4f}")

    # Experiment 4: Query fusion (balanced)
    print("Running: query fusion (balanced)...")
    r4 = run_experiment(
        name="fusion_balanced",
        enable_query_fusion=True,
        rules_path=RULES_PATH,
        raw_weight=0.45, keyword_weight=0.35, industry_weight=0.2,
    )
    experiments.append({
        "id": "fusion_balanced",
        "name": "查询融合 (raw=0.45, kw=0.35, ind=0.2)",
        "config": {"query_fusion": True, "raw_weight": 0.45, "keyword_weight": 0.35, "industry_weight": 0.2},
        "recall@5": r4["recall@5"],
        "mrr": r4["mrr"],
        "ndcg@5": r4["ndcg@5"],
    })
    print(f"  Recall@5={r4['recall@5']:.4f}, MRR={r4['mrr']:.4f}, NDCG@5={r4['ndcg@5']:.4f}")

    # --- Summary ---
    best_recall = max(experiments, key=lambda x: x["recall@5"])
    best_mrr = max(experiments, key=lambda x: x["mrr"])

    results = {
        "dataset": {
            "num_queries": r1["num_queries"],
            "queries_path": str(QUERIES_PATH),
            "qrels_path": str(QRELS_PATH),
        },
        "experiments": experiments,
        "summary": {
            "best_recall": best_recall["id"],
            "best_recall_value": best_recall["recall@5"],
            "best_mrr": best_mrr["id"],
            "best_mrr_value": best_mrr["mrr"],
        },
    }

    output_path = OUTPUT_DIR / "experiments.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResults saved to {output_path}")

    # Print comparison table
    print("\n--- 对比表 ---")
    print(f"{'实验':<40} {'Recall@5':>9} {'MRR':>8} {'NDCG@5':>9}")
    print("-" * 70)
    for exp in experiments:
        print(f"{exp['name']:<40} {exp['recall@5']:>9.4f} {exp['mrr']:>8.4f} {exp['ndcg@5']:>9.4f}")


if __name__ == "__main__":
    main()
