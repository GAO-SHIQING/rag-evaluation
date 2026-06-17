# -*- coding: utf-8 -*-
"""CLI 入口：索引构建 + 检索 + 评估。

用法：
    python -m src.cli index --categories data/categories.json
    python -m src.cli search --query "火锅店招牌" --index-dir data
    python -m src.cli evaluate --queries data/queries.json --qrels data/qrels.json --index-dir data
"""

import argparse
import json
import sys
from pathlib import Path

from .embedding import encode_query  # noqa: F401  # 预加载可用
from .evaluator import load_qrels, run_evaluation
from .indexer import build_index, load_categories, save_index
from .retriever import retrieve


def _resolve_data_dir(path_str: str) -> Path:
    """解析数据目录，默认为项目根下的 data/。"""
    if path_str:
        return Path(path_str).resolve()
    return Path(__file__).resolve().parent.parent / "data"


def cmd_index(args):
    """构建向量索引。"""
    categories_path = Path(args.categories).resolve()
    output_dir = Path(args.output) if args.output else _resolve_data_dir("")

    print(f"加载分类目数据: {categories_path}")
    categories = load_categories(categories_path)
    print(f"  共 {len(categories)} 条")

    print(f"构建向量索引 (model={args.model})...")
    vectors, items, meta = build_index(
        categories,
        model_name=args.model,
        batch_size=args.batch_size,
    )

    vectors_path, meta_path, faiss_path = save_index(vectors, meta, output_dir)
    print(f"向量文件: {vectors_path}  ({vectors.shape})")
    print(f"FAISS索引: {faiss_path}")
    print(f"元数据:   {meta_path}  ({len(items)} items)")
    print("完成。")


def cmd_search(args):
    """单条查询检索。"""
    data_dir = _resolve_data_dir(args.index_dir or "")
    vectors_path = data_dir / "vectors.npy"
    meta_path = data_dir / "meta.json"
    faiss_path = data_dir / "index.faiss"
    rules_path = Path(args.rules) if args.rules else None

    results = retrieve(
        query=args.query,
        vectors_path=vectors_path,
        meta_path=meta_path,
        faiss_index_path=faiss_path,
        model_name=args.model,
        top_k=args.top_k,
        enable_query_fusion=not args.no_fusion,
        raw_weight=args.raw_weight,
        keyword_weight=args.keyword_weight,
        industry_weight=args.industry_weight,
        rules_path=rules_path,
        rules_profile=args.profile,
    )

    if not results:
        print("(无结果)")
        return

    for i, r in enumerate(results, 1):
        level_path = " > ".join(
            x for x in [r["level1_name"], r["level2_name"], r["level3_name"], r["category_name"]] if x
        )
        print(f"{i}. [{r['score']:.4f}] {level_path}  (id={r['category_id']})")


def cmd_evaluate(args):
    """运行评估。"""
    data_dir = _resolve_data_dir(args.index_dir or "")
    vectors_path = data_dir / "vectors.npy"
    meta_path = data_dir / "meta.json"
    faiss_path = data_dir / "index.faiss"
    rules_path = Path(args.rules) if args.rules else None

    # 加载 queries
    with Path(args.queries).resolve().open("r", encoding="utf-8") as f:
        queries_raw = json.load(f)

    if isinstance(queries_raw, dict):
        queries = {str(k): str(v) for k, v in queries_raw.items()}
    elif isinstance(queries_raw, list):
        queries = {item["query_id"]: item["query_text"] for item in queries_raw}
    else:
        raise ValueError("queries 文件格式错误，需为 dict 或 list。")

    # 加载 qrels
    qrels = load_qrels(Path(args.qrels).resolve())

    print(f"查询数: {len(queries)}, 标注数: {len(qrels)}")
    print(f"向量索引: {vectors_path}")
    print(f"FAISS索引: {faiss_path}")
    print(f"模型: {args.model}")

    if not args.no_fusion:
        print(f"查询融合: 启用 (raw={args.raw_weight}, kw={args.keyword_weight}, ind={args.industry_weight})")
    else:
        print("查询融合: 禁用")

    # 逐 query 检索
    retrieved = {}
    for qid, text in queries.items():
        results = retrieve(
            query=text,
            vectors_path=vectors_path,
            meta_path=meta_path,
            faiss_index_path=faiss_path,
            model_name=args.model,
            top_k=args.top_k,
            enable_query_fusion=not args.no_fusion,
            raw_weight=args.raw_weight,
            keyword_weight=args.keyword_weight,
            industry_weight=args.industry_weight,
            rules_path=rules_path,
            rules_profile=args.profile,
        )
        retrieved[qid] = [r["category_id"] for r in results]

    # 计算指标
    eval_result = run_evaluation(queries, qrels, retrieved, k=args.eval_k)

    print(f"\n--- 评估结果 ---")
    print(f"  Recall@{args.eval_k}: {eval_result[f'recall@{args.eval_k}']:.4f}")
    print(f"  MRR:            {eval_result['mrr']:.4f}")
    print(f"  NDCG@{args.eval_k}: {eval_result[f'ndcg@{args.eval_k}']:.4f}")
    print(f"  Queries:        {eval_result['num_queries']}")

    # 输出详情
    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(eval_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n结果已保存: {output_path}")

    # 逐 query 明细
    if args.verbose:
        print("\n--- 逐 Query 明细 ---")
        for qid, detail in eval_result["details"].items():
            print(f"  {qid}: {detail['query'][:50]}...")
            print(f"    recall={detail['recall']:.3f}, mrr={detail['mrr']:.3f}, ndcg={detail['ndcg']:.3f}")
            print(f"    retrieved={detail['retrieved']}")
            print(f"    relevant={detail['relevant']}")


def main():
    parser = argparse.ArgumentParser(description="RAG 检索评估工具")
    sub = parser.add_subparsers(dest="command")

    # --- index ---
    p_idx = sub.add_parser("index", help="构建向量索引")
    p_idx.add_argument("--categories", default="data/categories.json", help="分类目 JSON 路径")
    p_idx.add_argument("--model", default="BAAI/bge-base-zh-v1.5", help="embedding 模型")
    p_idx.add_argument("--batch-size", type=int, default=64, help="编码批大小")
    p_idx.add_argument("--output", default="", help="输出目录（默认 data/）")

    # --- search ---
    p_search = sub.add_parser("search", help="单条查询检索")
    p_search.add_argument("--query", required=True, help="查询文本")
    p_search.add_argument("--model", default="BAAI/bge-base-zh-v1.5", help="embedding 模型")
    p_search.add_argument("--index-dir", default="", help="索引目录（默认 data/）")
    p_search.add_argument("--top-k", type=int, default=10, help="返回数量")
    p_search.add_argument("--no-fusion", action="store_true", help="禁用查询融合")
    p_search.add_argument("--raw-weight", type=float, default=0.2)
    p_search.add_argument("--keyword-weight", type=float, default=0.5)
    p_search.add_argument("--industry-weight", type=float, default=0.3)
    p_search.add_argument("--rules", default="", help="规则配置文件路径")
    p_search.add_argument("--profile", default="", help="规则 profile 名称")

    # --- evaluate ---
    p_eval = sub.add_parser("evaluate", help="运行评估")
    p_eval.add_argument("--queries", required=True, help="查询文件 JSON 路径")
    p_eval.add_argument("--qrels", required=True, help="相关性标注 JSON 路径")
    p_eval.add_argument("--model", default="BAAI/bge-base-zh-v1.5", help="embedding 模型")
    p_eval.add_argument("--index-dir", default="", help="索引目录（默认 data/）")
    p_eval.add_argument("--top-k", type=int, default=10, help="检索返回数量")
    p_eval.add_argument("--eval-k", type=int, default=5, help="评估截断位置")
    p_eval.add_argument("--no-fusion", action="store_true", help="禁用查询融合")
    p_eval.add_argument("--raw-weight", type=float, default=0.2)
    p_eval.add_argument("--keyword-weight", type=float, default=0.5)
    p_eval.add_argument("--industry-weight", type=float, default=0.3)
    p_eval.add_argument("--rules", default="", help="规则配置文件路径")
    p_eval.add_argument("--profile", default="", help="规则 profile 名称")
    p_eval.add_argument("--output", default="", help="评估结果输出 JSON 路径")
    p_eval.add_argument("--verbose", "-v", action="store_true", help="输出逐 query 明细")

    args = parser.parse_args()
    if args.command == "index":
        cmd_index(args)
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
