# -*- coding: utf-8 -*-
"""向量索引构建，从 ComfyUI-QING Convert_data_vectors.py 提取核心逻辑。"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .embedding import encode

# 候选文本模板（与 ComfyUI-QING ConvertDataToVectors._build_candidate_text 一致）
_CANDIDATE_TEMPLATE = "{category_name} | 大类: {level1} | 业态: {level2} | 三级: {level3}"


def build_candidate_text(item: Dict) -> str:
    """为单个 category 构建检索候选文本。"""
    aliases = ", ".join(item.get("aliases", []))
    keywords = ", ".join(item.get("keywords", []))
    parts = [
        item.get("category_name", ""),
        f"大类: {item.get('level1_name', '')}",
        f"业态: {item.get('level2_name', '')}",
        f"三级: {item.get('level3_name', '')}",
    ]
    if aliases:
        parts.append(f"别名: {aliases}")
    if keywords:
        parts.append(f"关键词: {keywords}")
    return " | ".join(parts)


def load_categories(path: Path) -> List[Dict]:
    """从 JSON 文件加载分类目数据并校验必填字段。"""
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    if not isinstance(rows, list) or not rows:
        raise ValueError("分类目 JSON 内容为空或格式非法（需为非空数组）。")

    required = ("category_id", "category_name")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"第 {i+1} 条不是对象。")
        for field in required:
            if field not in row:
                raise ValueError(f"第 {i+1} 条缺少必填字段: {field}")

    return rows


def build_index(
    categories: List[Dict],
    model_name: str = "BAAI/bge-base-zh-v1.5",
    batch_size: int = 64,
) -> Tuple[np.ndarray, List[Dict], Dict]:
    """构建向量索引。

    Args:
        categories: 分类目数据列表。
        model_name: embedding 模型名称。
        batch_size: 编码批大小。

    Returns:
        (vectors, items, meta) 三元组：
        - vectors: shape=(N, dim) 的 float32 向量矩阵。
        - items: 元数据条目列表。
        - meta: 完整元信息字典（含 vector_dim + items）。
    """
    texts = [build_candidate_text(row) for row in categories]

    vectors = encode(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        normalize=True,
        show_progress=True,
    )

    vector_dim = int(vectors.shape[1])
    items = []
    for row, text in zip(categories, texts):
        items.append({
            "category_id": row.get("category_id"),
            "category_name": row.get("category_name", ""),
            "level1_name": row.get("level1_name", ""),
            "level2_name": row.get("level2_name", ""),
            "level3_name": row.get("level3_name", ""),
            "candidate_text": text,
        })

    meta = {
        "vector_dim": vector_dim,
        "model_name": model_name,
        "items": items,
    }

    return vectors, items, meta


def save_index(
    vectors: np.ndarray,
    meta: Dict,
    save_dir: Path,
) -> Tuple[Path, Path, Path]:
    """保存向量矩阵、FAISS 索引与元数据到文件。

    Returns:
        (vectors_path, meta_path, faiss_path)
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = save_dir / "vectors.npy"
    meta_path = save_dir / "meta.json"
    faiss_path = save_dir / "index.faiss"

    vectors = vectors.astype(np.float32, copy=False)
    np.save(str(vectors_path), vectors)
    faiss_index = build_faiss_index(vectors)
    write_faiss_index(faiss_index, faiss_path)
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return vectors_path, meta_path, faiss_path


def build_faiss_index(vectors: np.ndarray):
    """基于已归一化向量构建 FAISS 内积索引。"""
    if vectors.ndim != 2:
        raise ValueError("向量矩阵格式错误，期望二维数组。")

    import faiss

    matrix = np.ascontiguousarray(vectors.astype(np.float32, copy=False))
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def write_faiss_index(index, path: Path) -> None:
    """将 FAISS 索引写入磁盘。"""
    import faiss

    faiss.write_index(index, str(path))


def load_faiss_index(
    faiss_path: Path,
    expected_dim: Optional[int] = None,
    expected_count: Optional[int] = None,
):
    """加载 FAISS 索引并校验维度/条数。"""
    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS 索引文件不存在: {faiss_path}")

    import faiss

    index = faiss.read_index(str(faiss_path))
    if expected_dim is not None and int(index.d) != int(expected_dim):
        raise ValueError(f"FAISS 索引维度不一致: index={index.d}, expected={expected_dim}")
    if expected_count is not None and int(index.ntotal) != int(expected_count):
        raise ValueError(f"FAISS 索引条数不一致: index={index.ntotal}, expected={expected_count}")
    return index


def load_index(
    vectors_path: Path,
    meta_path: Path,
) -> Tuple[np.ndarray, Dict]:
    """加载向量文件与元数据。"""
    if not vectors_path.exists():
        raise FileNotFoundError(f"向量文件不存在: {vectors_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"元数据文件不存在: {meta_path}")

    vectors = np.load(str(vectors_path))
    if vectors.ndim != 2:
        raise ValueError("向量矩阵格式错误，期望二维数组。")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    items = meta.get("items", [])
    if len(items) != vectors.shape[0]:
        raise ValueError(
            f"向量条数与元数据不一致: vectors={vectors.shape[0]}, items={len(items)}"
        )

    return vectors.astype(np.float32, copy=False), meta
