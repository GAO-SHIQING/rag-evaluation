# -*- coding: utf-8 -*-
"""查询解析器：文本规范化 → 字段提取 → 多路查询变体构建。
从 ComfyUI-QING Category_Vector_Matcher.py 完整提取规则解析逻辑。
"""

import json
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_RULES_CACHE: dict = {}
_RULES_LOCK = threading.Lock()

# 规则文件默认位置（相对于本项目根目录）
RULES_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "vector_matcher_rules.json"


def _normalize_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return " ".join(text.split())


def _merge_dict(base: Dict, override: Dict) -> Dict:
    """递归合并字典，override 覆盖 base。"""
    result = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_dict(result.get(key, {}), value)
        else:
            result[key] = value
    return result


# --- 规则加载 ---

def load_rules_config(
    rules_path: Optional[Path] = None,
) -> Tuple[Dict, str, bool]:
    """加载规则配置文件并缓存。

    Args:
        rules_path: 规则文件路径，为 None 时使用默认路径。

    Returns:
        (config, source, available)：
        - config: 完整的规则配置字典。
        - source: 文件来源标识 ("file", "missing", "invalid")。
        - available: 是否成功加载。
    """
    target = Path(rules_path) if rules_path else RULES_DEFAULT_PATH

    try:
        resolved = target.resolve()
    except Exception:
        resolved = target
    cache_key = str(resolved)

    with _RULES_LOCK:
        cached = _RULES_CACHE.get(cache_key)
        exists = target.exists() and target.is_file()
        mtime = target.stat().st_mtime if exists else None
        if cached and cached.get("mtime") == mtime:
            return cached["config"], cached["source"], bool(cached.get("available", False))

        if not exists:
            _RULES_CACHE[cache_key] = {
                "mtime": None, "config": {}, "source": "missing", "available": False,
            }
            return {}, "missing", False

        try:
            with target.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            raw = raw if isinstance(raw, dict) else {}
            profiles = raw.get("profiles", {}) if isinstance(raw, dict) else {}
            if not isinstance(profiles, dict) or len(profiles) == 0:
                raise ValueError("rules_json_missing_profiles")
            merged = raw
            source = str(target)
            available = True
        except Exception:
            merged = {}
            source = "invalid"
            available = False

        _RULES_CACHE[cache_key] = {
            "mtime": mtime, "config": merged, "source": source, "available": available,
        }
        return merged, source, available


def resolve_rules_profile(config: Dict, profile_name: str = "") -> Tuple[str, Dict]:
    """从配置中选取指定 profile，合并 base 规则。"""
    base_rules = config.get("base", {}) if isinstance(config, dict) else {}
    base_rules = base_rules if isinstance(base_rules, dict) else {}
    profiles = config.get("profiles", {}) if isinstance(config, dict) else {}
    profiles = profiles if isinstance(profiles, dict) else {}
    default_profile = (
        str(config.get("default_profile", "general")) if isinstance(config, dict) else "general"
    )
    requested = (profile_name or "").strip()

    candidate = requested or default_profile
    if candidate in profiles and isinstance(profiles[candidate], dict):
        return candidate, _merge_dict(base_rules, profiles[candidate])
    if default_profile in profiles and isinstance(profiles[default_profile], dict):
        return default_profile, _merge_dict(base_rules, profiles[default_profile])
    for name, profile in profiles.items():
        if isinstance(profile, dict):
            return str(name), _merge_dict(base_rules, profile)
    return "", {}


# --- 字段提取 ---

def _extract_field_value(text: str, labels: List[str], separators: List[str]) -> str:
    """从文本中提取字段值，如「行业为餐饮」→ 「餐饮」。"""
    if not text:
        return ""
    label_group = "|".join(re.escape(x) for x in labels if x)
    sep_group = "|".join(re.escape(x) for x in separators if x)
    if not label_group:
        return ""
    if not sep_group:
        sep_group = re.escape("为")
    pattern = rf"(?:{label_group})\s*(?:{sep_group})\s*([^，。,；;、\n\r]+)"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return ""
    return _normalize_text(match.group(1))


def _clean_by_markers(text: str, markers: List[str]) -> str:
    """移除文本中的标记词。"""
    out = str(text or "")
    for marker in markers:
        m = str(marker or "").strip()
        if m:
            out = out.replace(m, " ")
    return _normalize_text(out)


def _infer_industry_by_keywords(
    text: str, industry_keyword_map: Dict[str, List[str]]
) -> Tuple[str, str]:
    """通过关键词匹配推断行业。"""
    source = _normalize_text(text)
    if not source:
        return "", ""

    for industry, keywords in industry_keyword_map.items():
        if not isinstance(keywords, list):
            continue
        cleaned = sorted(
            [str(k).strip() for k in keywords if str(k).strip()],
            key=lambda x: len(x), reverse=True,
        )
        for kw in cleaned:
            if kw in source:
                return _normalize_text(industry), kw
    return "", ""


def _extract_shopfront_from_chunk(
    chunk: str,
    strip_markers: List[str],
    shopfront_nouns: List[str],
    prefix_max_length: int,
    chunk_stop_pattern: str,
) -> str:
    """从文本片段中提取门头实体（如「木质招牌」）。"""
    text = _normalize_text(chunk)
    if not text:
        return ""

    nouns = [str(x).strip() for x in shopfront_nouns if str(x).strip()]
    if not nouns:
        return ""

    noun_group = "|".join(re.escape(x) for x in nouns)
    max_len = max(1, int(prefix_max_length))
    stop = chunk_stop_pattern if str(chunk_stop_pattern or "").strip() else "，。,；;、\\n\\r"
    pattern = rf"([^{stop}]{{1,{max_len}}}?)({noun_group})"
    m = re.search(pattern, text)
    if not m:
        return ""

    prefix = _normalize_text(m.group(1))
    prefix = prefix.replace("的", " ")
    prefix = _clean_by_markers(prefix, strip_markers)
    if len(prefix) < 2:
        return ""
    noun = _normalize_text(m.group(2))
    return _normalize_text(f"{prefix}{noun}")


# --- 查询变体构建 ---

def build_query_variants(text: str, rules: Dict) -> Dict[str, str]:
    """将原始查询文本解析为多个变体：raw / keyword / industry / style / shopfront / structured_query。

    与 ComfyUI-QING Category_Vector_Matcher._build_query_variants 完全一致。
    """
    normalized = _normalize_text(text)

    # 从 rules 提取配置
    industry_labels = rules.get("industry_labels", rules.get("field_labels", []))
    style_labels = rules.get("style_labels", [])
    shopfront_labels = rules.get("shopfront_labels", [])
    separators = rules.get("field_separators", [])
    split_pattern = str(rules.get("split_pattern", r"[，,。；;、\n\r]+"))
    value_split_pattern = str(rules.get("value_split_pattern", r"(?:为|是|:|：)"))
    stop_markers = rules.get("stop_markers", [])
    strip_markers = rules.get("strip_markers", stop_markers)
    style_keywords = rules.get("style_keywords", [])
    industry_keyword_map = rules.get("industry_keyword_map", {})
    shopfront_nouns = rules.get("shopfront_nouns", shopfront_labels)
    shopfront_prefix_max_length = int(rules.get("shopfront_prefix_max_length", 40))
    chunk_stop_pattern = str(rules.get("chunk_stop_pattern", "，。,；;、\\n\\r"))
    exclude_from_keyword = rules.get("exclude_from_keyword", [])
    max_keyword_chunks = int(rules.get("max_keyword_chunks", 6))
    min_keyword_length = int(rules.get("min_keyword_length", 2))

    # 清洗列表
    industry_labels = [str(x).strip() for x in industry_labels if str(x).strip()]
    style_labels = [str(x).strip() for x in style_labels if str(x).strip()]
    shopfront_labels = [str(x).strip() for x in shopfront_labels if str(x).strip()]
    shopfront_nouns = [str(x).strip() for x in shopfront_nouns if str(x).strip()]
    separators = [str(x) for x in separators if str(x)]
    stop_markers = [str(x).strip() for x in stop_markers if str(x).strip()]
    strip_markers = [str(x).strip() for x in strip_markers if str(x).strip()]
    exclude_from_keyword = [str(x).strip() for x in exclude_from_keyword if str(x).strip()]
    style_keywords = sorted(
        [str(x).strip() for x in style_keywords if str(x).strip()],
        key=lambda x: len(x), reverse=True,
    )
    industry_keyword_map = {
        _normalize_text(str(k)): [str(x).strip() for x in v if str(x).strip()]
        for k, v in (industry_keyword_map.items() if isinstance(industry_keyword_map, dict) else [])
        if _normalize_text(str(k))
    }

    # Step 1: 抽取结构化字段
    industry_value = _extract_field_value(normalized, industry_labels, separators)
    style_value = _extract_field_value(normalized, style_labels, separators)
    shopfront_value = _extract_field_value(normalized, shopfront_labels, separators)

    # Step 2: 行业推断
    if not industry_value:
        inferred_industry, inferred_keyword = _infer_industry_by_keywords(normalized, industry_keyword_map)
        if inferred_industry:
            industry_value = inferred_industry
            if not shopfront_value and inferred_keyword:
                shopfront_value = _normalize_text(inferred_keyword)

    # Step 3: 风格关键词匹配
    if not style_value:
        for sk in style_keywords:
            if sk in normalized:
                style_value = sk
                break

    # Step 4: 分句提取关键词
    chunks = re.split(split_pattern, normalized)
    keyword_chunks: list = []
    for chunk in chunks:
        c = _normalize_text(chunk)
        if not c:
            continue

        # 提取门头
        if not shopfront_value:
            extracted = _extract_shopfront_from_chunk(
                c, strip_markers, shopfront_nouns,
                shopfront_prefix_max_length, chunk_stop_pattern,
            )
            if extracted:
                shopfront_value = extracted

        # 风格匹配
        if not style_value:
            for sk in style_keywords:
                if sk in c:
                    style_value = sk
                    break

        # 「xx为yy / xx:yy」→ 保留右侧值
        rhs = re.split(value_split_pattern, c, maxsplit=1)
        if len(rhs) == 2:
            c = _normalize_text(rhs[1]) or c

        # 清洗
        c = _clean_by_markers(c, strip_markers)
        if any(marker == c for marker in stop_markers):
            continue
        if any(marker in c for marker in exclude_from_keyword):
            continue
        if len(c) >= min_keyword_length:
            keyword_chunks.append(c)

    # Step 5: 组装关键词列表（结构化片段优先）
    structured_parts = [industry_value, shopfront_value, style_value]
    structured_parts = [x for x in structured_parts if _normalize_text(x)]
    for p in reversed(structured_parts):
        if p not in keyword_chunks:
            keyword_chunks.insert(0, p)

    # 去重
    deduped = []
    seen = set()
    for item in keyword_chunks:
        key = _normalize_text(item)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    keyword_value = " ".join(deduped[:max_keyword_chunks])

    return {
        "raw": normalized,
        "keyword": keyword_value,
        "industry": industry_value,
        "style": style_value,
        "shopfront": shopfront_value,
        "structured_query": " ".join(structured_parts),
    }
