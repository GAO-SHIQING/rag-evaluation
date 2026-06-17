# -*- coding: utf-8 -*-
"""BGE 模型加载与编码，从 ComfyUI-QING _embedding_utils.py 提取。"""

import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

# BGE 查询指令前缀
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict = {}


def _find_modelscope_path(name: str) -> str:
    """在 ModelScope 缓存中查找模型路径。"""
    modelscope_root = Path.home() / ".cache" / "modelscope"
    if not modelscope_root.exists():
        return ""

    # ModelScope 缓存使用 HuggingFace 风格: org/repo_name
    candidate = modelscope_root / name
    if candidate.exists() and candidate.is_dir():
        return str(candidate)

    # 也尝试下划线替代形式: org___repo___name
    alt_name = name.replace("/", "___")
    alt = modelscope_root / alt_name
    if alt.exists() and alt.is_dir():
        return str(alt)

    return ""


def resolve_model_path(name: str) -> str:
    """解析模型名称或路径。优先本地路径 → ModelScope 缓存 → sentence-transformers 自动下载。"""
    value = (name or "").strip()
    if not value:
        value = "BAAI/bge-base-zh-v1.5"
    p = Path(value)
    if p.exists():
        return str(p.resolve())

    # 尝试 ModelScope 缓存
    ms_path = _find_modelscope_path(value)
    if ms_path:
        return ms_path

    return value


def load_model(model_name: str = "BAAI/bge-base-zh-v1.5"):
    """线程安全地加载 sentence-transformers 模型并缓存。"""
    key = resolve_model_path(model_name)

    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(key)
        _MODEL_CACHE[key] = model
        return model


def encode(
    texts: List[str],
    model_name: str = "BAAI/bge-base-zh-v1.5",
    batch_size: int = 64,
    normalize: bool = True,
    show_progress: bool = False,
    query_mode: bool = False,
) -> np.ndarray:
    """将文本列表编码为向量矩阵。

    Args:
        texts: 待编码文本列表。
        model_name: 模型名称或路径。
        batch_size: 批大小。
        normalize: 是否 L2 归一化。
        show_progress: 是否显示进度条。
        query_mode: 是否为查询模式（自动添加 BGE 查询指令前缀）。

    Returns:
        shape=(len(texts), dim) 的 float32 向量矩阵。
    """
    model = load_model(model_name)

    if query_mode:
        texts = [f"{QUERY_INSTRUCTION}{t}" for t in texts]

    vectors = model.encode(
        texts,
        batch_size=max(1, batch_size),
        show_progress_bar=show_progress,
        normalize_embeddings=normalize,
    )
    return np.asarray(vectors, dtype=np.float32)


def encode_query(
    text: str,
    model_name: str = "BAAI/bge-base-zh-v1.5",
) -> np.ndarray:
    """编码单条查询文本（自动添加 BGE 指令前缀 + 归一化）。"""
    return encode([text], model_name=model_name, query_mode=True)[0]
