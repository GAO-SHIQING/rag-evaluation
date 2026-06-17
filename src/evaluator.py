# -*- coding: utf-8 -*-
"""检索评估指标：Recall@k, MRR, NDCG@k。"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    """加载 relevance judgments。

    文件格式：
    {
      "q001": {"cat_012": 3, "cat_045": 2},
      ...
    }

    Returns:
        {query_id: {doc_id: relevance_grade}}
    """
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): {str(d): int(g) for d, g in v.items()} for k, v in raw.items()}


def recall_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int = 5,
) -> float:
    """Recall@k：前 k 个结果中命中了多少相关文档。

    Args:
        retrieved_ids: 检索系统返回的文档 ID 列表（按 rank 排序）。
        relevant_ids: 标注的相关文档 ID 列表。
        k: 截断位置。

    Returns:
        [0, 1] 的召回率。
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in set(relevant_ids))
    return hits / len(relevant_ids)


def mrr(
    retrieved_ids: List[str],
    relevant_ids: List[str],
) -> float:
    """MRR (Mean Reciprocal Rank)：第一个相关文档的排名倒数。

    Args:
        retrieved_ids: 检索系统返回的文档 ID 列表（按 rank 排序）。
        relevant_ids: 标注的相关文档 ID 列表。

    Returns:
        [0, 1] 的倒数排名，未命中返回 0.0。
    """
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: List[str],
    relevance_map: Dict[str, int],
    k: int = 5,
) -> float:
    """NDCG@k：考虑排序位置和相关性等级的归一化折损累增增益。

    Args:
        retrieved_ids: 检索系统返回的文档 ID 列表（按 rank 排序）。
        relevance_map: {doc_id: relevance_grade}，relevance_grade 为整数。
        k: 截断位置。

    Returns:
        [0, 1] 的 NDCG 值。
    """
    if not relevance_map:
        return 0.0

    top_k = retrieved_ids[:k]

    # DCG
    dcg = 0.0
    for rank, rid in enumerate(top_k, start=1):
        rel = relevance_map.get(rid, 0)
        if rel > 0:
            dcg += (2 ** rel - 1) / np.log2(rank + 1)

    # IDCG（理想排序：所有相关文档按 relevance 降序排列）
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        if rel > 0:
            idcg += (2 ** rel - 1) / np.log2(rank + 1)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def run_evaluation(
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    retrieved: Dict[str, List[str]],
    k: int = 5,
) -> Dict:
    """运行完整评估。

    Args:
        queries: {query_id: query_text}
        qrels: {query_id: {doc_id: relevance_grade}}
        retrieved: {query_id: [doc_id, ...]}  检索系统返回的排序列表
        k: 评估截断位置。

    Returns:
        包含各 metric 均值和逐 query 明细的字典。
    """
    all_recall = []
    all_mrr = []
    all_ndcg = []
    details = {}

    for qid in qrels:
        if qid not in retrieved:
            continue
        ret_ids = retrieved[qid]
        rel_map = qrels[qid]
        rel_ids = list(rel_map.keys())

        r = recall_at_k(ret_ids, rel_ids, k=k)
        m = mrr(ret_ids, rel_ids)
        n = ndcg_at_k(ret_ids, rel_map, k=k)

        all_recall.append(r)
        all_mrr.append(m)
        all_ndcg.append(n)

        details[qid] = {
            "query": queries.get(qid, ""),
            "recall": round(r, 4),
            "mrr": round(m, 4),
            "ndcg": round(n, 4),
            "retrieved": ret_ids[:k],
            "relevant": rel_ids,
        }

    n = len(all_recall) or 1

    return {
        "num_queries": len(all_recall),
        f"recall@{k}": round(np.mean(all_recall), 4),
        "mrr": round(np.mean(all_mrr), 4),
        f"ndcg@{k}": round(np.mean(all_ndcg), 4),
        "details": details,
    }
