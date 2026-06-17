# -*- coding: utf-8 -*-
"""FAISS index persistence and retrieval tests."""

import json

import numpy as np

from src import retriever
from src.indexer import load_faiss_index, save_index


def _meta():
    return {
        "vector_dim": 2,
        "model_name": "test-model",
        "items": [
            {
                "category_id": "a",
                "category_name": "Alpha",
                "level1_name": "",
                "level2_name": "",
                "level3_name": "",
            },
            {
                "category_id": "b",
                "category_name": "Beta",
                "level1_name": "",
                "level2_name": "",
                "level3_name": "",
            },
        ],
    }


def test_save_index_writes_loadable_faiss_index(tmp_path):
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    vectors_path, meta_path, faiss_path = save_index(vectors, _meta(), tmp_path)

    assert vectors_path.exists()
    assert meta_path.exists()
    assert faiss_path.exists()

    index = load_faiss_index(faiss_path, expected_dim=2, expected_count=2)
    scores, indices = index.search(np.asarray([[1.0, 0.0]], dtype=np.float32), 2)

    assert indices.tolist() == [[0, 1]]
    assert scores.tolist()[0][0] == 1.0


def test_retrieve_without_fusion_uses_faiss_index(tmp_path, monkeypatch):
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    _, meta_path, faiss_path = save_index(vectors, _meta(), tmp_path)
    vectors_path = tmp_path / "missing_vectors.npy"

    def fake_encode_query(text, model_name):
        return np.asarray([0.0, 1.0], dtype=np.float32)

    monkeypatch.setattr(retriever, "encode_query", fake_encode_query)
    monkeypatch.setattr(retriever, "load_rules_config", lambda rules_path=None: ({}, "missing", False))
    retriever._INDEX_CACHE.clear()

    results = retriever.retrieve(
        query="beta",
        vectors_path=vectors_path,
        meta_path=meta_path,
        faiss_index_path=faiss_path,
        enable_query_fusion=False,
        top_k=2,
    )

    assert [r["category_id"] for r in results] == ["b", "a"]
