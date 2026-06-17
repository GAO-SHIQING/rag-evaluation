# -*- coding: utf-8 -*-
"""检索器：查询编码 → 相似度计算 → Top-K 排序。
从 ComfyUI-QING Category_Vector_Matcher.py 提取核心逻辑，去掉 ComfyUI 节点封装。
"""

import threading
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .embedding import encode, encode_query, QUERY_INSTRUCTION
from .indexer import load_faiss_index, load_index
from .query_parser import build_query_variants, load_rules_config, resolve_rules_profile

_INDEX_CACHE: dict = {}
_INDEX_LOCK = threading.Lock()

SearchResult = List[Dict]  # [{"category_id", "category_name", "score", "level1_name", ...}, ...]


def _normalize_text(text: str) -> str:
    """文本规范化：去首尾空白，合并连续空格。"""
    text = (text or "").strip()
    if not text:
        return ""
    return " ".join(text.split())


def load_cached_index(
    vectors_path: Path,
    meta_path: Path,
) -> Tuple[np.ndarray, Dict]:
    """线程安全地加载并缓存向量矩阵。"""
    cache_key = ("vectors", str(vectors_path.resolve()), str(meta_path.resolve()))
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    with _INDEX_LOCK:
        if cache_key in _INDEX_CACHE:
            return _INDEX_CACHE[cache_key]
        vectors, meta = load_index(vectors_path, meta_path)
        _INDEX_CACHE[cache_key] = (vectors, meta)
        return vectors, meta


def load_cached_faiss_index(
    faiss_index_path: Path,
    meta_path: Path,
):
    """线程安全地加载并缓存 FAISS 索引与元数据。"""
    cache_key = ("faiss", str(faiss_index_path.resolve()), str(meta_path.resolve()))
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    with _INDEX_LOCK:
        if cache_key in _INDEX_CACHE:
            return _INDEX_CACHE[cache_key]

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        items = meta.get("items", [])
        index = load_faiss_index(
            faiss_index_path,
            expected_dim=meta.get("vector_dim"),
            expected_count=len(items),
        )
        _INDEX_CACHE[cache_key] = (index, meta)
        return index, meta


def retrieve(
    query: str,
    vectors_path: Path,
    meta_path: Path,
    faiss_index_path: Optional[Path] = None,
    model_name: str = "BAAI/bge-base-zh-v1.5",
    top_k: int = 10,
    enable_query_fusion: bool = True,
    raw_weight: float = 0.2,
    keyword_weight: float = 0.5,
    industry_weight: float = 0.3,
    rules_path: Optional[Path] = None,
    rules_profile: str = "",
) -> SearchResult:
    """检索：对 query 进行编码，计算与所有 category 向量的余弦相似度，返回 top-k。

    Args:
        query: 用户输入文本。
        vectors_path: vectors.npy 文件路径。
        meta_path: meta.json 文件路径。
        faiss_index_path: index.faiss 文件路径（可选，默认与 vectors.npy 同目录）。
        model_name: embedding 模型名称。
        top_k: 返回前 k 个结果。
        enable_query_fusion: 是否启用多路查询融合。
        raw_weight: 原始文本路由权重。
        keyword_weight: 关键词路由权重。
        industry_weight: 行业路由权重。
        rules_path: 规则配置文件路径（可选）。
        rules_profile: 规则 profile 名称。

    Returns:
        按 score 降序排列的结果列表。
    """
    text = _normalize_text(query)
    if not text:
        return []

    if faiss_index_path is None:
        faiss_index_path = Path(vectors_path).with_name("index.faiss")

    # --- 规则加载 ---
    rules_config, rules_source, rules_available = load_rules_config(rules_path)
    active_profile, active_rules = (
        resolve_rules_profile(rules_config, rules_profile) if rules_available else ("", {})
    )
    query_variants = (
        build_query_variants(text, active_rules)
        if rules_available
        else {"raw": text, "keyword": "", "industry": ""}
    )

    effective_fusion = bool(enable_query_fusion and rules_available)

    # --- 查询编码 ---
    if effective_fusion:
        vectors, meta = load_cached_index(vectors_path, meta_path)
        items: List[Dict] = meta.get("items", [])
        query_payloads = []
        if raw_weight > 0 and query_variants["raw"]:
            query_payloads.append({
                "text": query_variants["raw"] or text,
                "weight": max(0.0, raw_weight),
            })
        keyword_text = str(query_variants.get("structured_query") or query_variants.get("keyword") or "").strip()
        if keyword_text and keyword_weight > 0:
            query_payloads.append({
                "text": keyword_text,
                "weight": max(0.0, keyword_weight),
            })
        if query_variants["industry"] and industry_weight > 0:
            query_payloads.append({
                "text": query_variants["industry"],
                "weight": max(0.0, industry_weight),
            })

        total_weight = sum(p["weight"] for p in query_payloads) or float(len(query_payloads))

        encoded = [f"{QUERY_INSTRUCTION}{p['text']}" for p in query_payloads]
        query_vectors = encode(encoded, model_name=model_name, normalize=True)

        scores = np.zeros(vectors.shape[0], dtype=np.float32)
        for p, qv in zip(query_payloads, query_vectors):
            qv_np = np.asarray(qv, dtype=np.float32)
            normalized_weight = p["weight"] / total_weight
            scores += (vectors @ qv_np) * normalized_weight
    else:
        faiss_index, meta = load_cached_faiss_index(faiss_index_path, meta_path)
        items = meta.get("items", [])
        query_vector = encode_query(text, model_name=model_name)
        query_matrix = np.asarray([query_vector], dtype=np.float32)
        k = min(top_k, len(items))
        score_matrix, index_matrix = faiss_index.search(query_matrix, k)
        top_idx = index_matrix[0]
        top_scores = score_matrix[0]

        seen_ids = set()
        results = []
        for idx, score in zip(top_idx, top_scores):
            if int(idx) < 0:
                continue
            row = items[int(idx)]
            cid = str(row.get("category_id", ""))
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            results.append({
                "category_id": cid,
                "category_name": row.get("category_name", ""),
                "score": float(score),
                "level1_name": row.get("level1_name", ""),
                "level2_name": row.get("level2_name", ""),
                "level3_name": row.get("level3_name", ""),
            })
            if len(results) >= k:
                break

        return results

    # --- Top-K 排序 + 按 category_id 去重 ---
    k = min(top_k, len(scores))
    top_idx = np.argpartition(-scores, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    seen_ids = set()
    results = []
    for idx in top_idx:
        row = items[int(idx)]
        cid = str(row.get("category_id", ""))
        score = float(scores[int(idx)])
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        results.append({
            "category_id": cid,
            "category_name": row.get("category_name", ""),
            "score": score,
            "level1_name": row.get("level1_name", ""),
            "level2_name": row.get("level2_name", ""),
            "level3_name": row.get("level3_name", ""),
        })
        if len(results) >= k:
            break

    return results
