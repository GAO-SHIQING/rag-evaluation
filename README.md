# RAG 检索系统评估

> 门店招牌案例检索 — embedding → 向量检索 → 评估指标

## Workflow

```mermaid
graph TD
    START((START)) --> index["index_node<br>分类目文本构造和 BGE 向量编码"]
    index --> persist["persist_node<br>写入 vectors.npy、index.faiss、meta.json"]
    persist --> search["search_node<br>用户 query 编码和 FAISS 检索"]
    search --> fusion{"启用查询融合"}
    fusion -->|"是"| parse["parse_node<br>规则解析行业、风格、门头关键词"]
    parse --> rerank["fusion_rank_node<br>多路 query 加权打分"]
    fusion -->|"否"| topk["topk_node<br>单向量 Top-K 排序"]
    rerank --> topk
    topk --> evaluate["evaluate_node<br>Recall@5、MRR、NDCG@5"]
    evaluate --> report["report_node<br>实验对比和失败案例分析"]
    report --> END((END))
```

节点职责：

- `index`: 读取 `categories.json`，构造包含类目、行业、业态、别名和关键词的候选文本，并用 BGE 模型编码。
- `persist`: 保存归一化向量矩阵、FAISS `IndexFlatIP` 索引和元数据，形成可复用的离线检索资产。
- `search`: 对用户 query 编码；单向量 baseline 直接走 FAISS 内积检索，内积等价于余弦相似度。
- `parse`: 在启用融合时，根据 `vector_matcher_rules.json` 提取行业、风格、门头等结构化片段。
- `fusion_rank`: 对 raw / keyword / industry 多路 query 做加权打分，用于对比规则融合是否带来收益。
- `evaluate`: 基于 `queries.json` 和 `qrels.json` 计算 Recall@5、MRR、NDCG@5。
- `report`: 输出实验指标、对比结论和失败案例，服务于项目展示和后续调优。

## 概述

独立 Python 项目，从 ComfyUI-QING「向量匹配」节点提取核心检索逻辑，加上评估层，实现可量化、可调优的 RAG 检索能力证明。

**核心能力**：
- 405 个门店分类目的向量索引，覆盖 7 个行业（餐饮、零售、住宿、服务、娱乐、汽车、政企）
- 基于 BGE 的 embedding + FAISS 余弦相似度检索
- 多路查询融合（规则驱动的 query 解析 + 加权打分）
- 3 个评估指标（Recall@5、MRR、NDCG@5）+ 标注数据集（30 条 query）

## 架构

```mermaid
graph LR
    subgraph index_build["索引构建"]
        A["categories.json"] --> B["候选文本构造"]
        B --> C["BGE embedding"]
        C --> D["FAISS IndexFlatIP"]
        D --> E[("index.faiss、vectors.npy、meta.json")]
    end

    subgraph retrieval["检索"]
        F["用户 query"] --> G["文本规范化"]
        G --> H{"规则可用"}
        H -->|"是"| I["字段提取和多路查询融合"]
        H -->|"否"| J["单向量编码"]
        I --> K["加权余弦相似度"]
        J --> K
        K --> L["Top-K 排序和去重"]
    end

    subgraph evaluation["评估"]
        M[("queries.json")] --> N["逐条检索"]
        N --> O["Recall@5、MRR、NDCG@5"]
        P[("qrels.json")] --> O
        O --> Q["评估报告"]
    end

    E --> K
```

## 安装

```bash
# 创建 conda 环境
conda create -n rag-eval python=3.11 -y
conda activate rag-eval

# 安装依赖
pip install -r requirements.txt

# [可选] 国内网络下载模型
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-base-zh-v1.5', cache_dir='~/.cache/modelscope')"

# 构建向量索引
python -m src.cli index --categories data/categories.json
```

## 用法

```bash
# 单条查询检索
python -m src.cli search --query "火锅店招牌" --top-k 5

# 运行评估
python -m src.cli evaluate \
  --queries data/queries.json \
  --qrels data/qrels.json \
  --output output/results.json \
  -v

# 对比实验
python experiments/baseline_vs_fusion.py
```

## 项目结构

```
rag-evaluation/
├── README.md
├── pyproject.toml
├── requirements.txt
├── data/
│   ├── categories.json             # 405 条分类目（7 行业）
│   ├── vector_matcher_rules.json   # 规则配置（与 ComfyUI-QING 兼容）
│   ├── index.faiss                 # FAISS IndexFlatIP 检索索引
│   ├── vectors.npy                 # 向量矩阵 (405 × 768)
│   ├── meta.json                   # 元数据
│   ├── queries.json                # 30 条标注 query
│   └── qrels.json                  # relevance judgments
├── src/
│   ├── embedding.py                # BGE 模型加载 + 编码
│   ├── indexer.py                  # FAISS 索引构建
│   ├── retriever.py                # 检索 + 查询融合
│   ├── query_parser.py             # 规则驱动查询解析
│   ├── evaluator.py                # Recall@k / MRR / NDCG@k
│   └── cli.py                      # CLI 入口
├── experiments/
│   └── baseline_vs_fusion.py       # 对比实验脚本
├── output/                         # 实验结果
└── tests/
    ├── test_evaluator.py           # 评估指标单元测试
    └── test_faiss_index.py         # FAISS 索引持久化与检索测试
```

---

## 评估报告

### 实验设置

| 项目 | 配置 |
|------|------|
| 数据集 | 30 条标注 query × 405 个分类目 |
| Embedding 模型 | `BAAI/bge-base-zh-v1.5` (768 维) |
| 向量存储 | FAISS `IndexFlatIP`（单向量检索）+ `vectors.npy`（查询融合加权打分） |
| 相似度 | 余弦相似度（向量已 L2 归一化，内积 = 余弦） |
| Query 类型 | 精确匹配 5 + 语义相似 8 + 歧义 7 + 短 query 5 + 跨领域 5 |
| 评估截断 | k=5 |

### 结果

| 实验 | Recall@5 | MRR | NDCG@5 |
|------|----------|-----|--------|
| **单向量 Baseline** | **0.6889** | **0.8236** | **0.7510** |
| 查询融合 (raw=0.2, kw=0.5, ind=0.3) | 0.6222 | 0.7406 | 0.6685 |
| 查询融合 (raw=0.7, kw=0.2, ind=0.1) | 0.6778 | 0.8264 | 0.7470 |
| 查询融合 (raw=0.45, kw=0.35, ind=0.2) | 0.6667 | 0.8236 | 0.7395 |

### 分析

#### 1. 单向量 Baseline 表现最佳

在当前 405 个分类目规模下，BGE 单向量编码 + 余弦相似度的表现最好（Recall@5=0.69）。多路查询融合反而降低指标，核心原因：

- **关键词碎片化**：规则解析将 "高端日料餐厅" 拆分为 "高端日料" + "餐厅"，丢失了 "日料" 与 "高端" 组合后的精确语义。单向量编码保留了完整的上下文。
- **权重稀释**：默认权重中 raw 仅占 20%，关键词占 50%，导致语义信息被噪声稀释。
- **General profile 不够适配**：通用规则的 stop_markers 将 "高端"、"餐厅" 等词过滤，反而损失了关键信息。

#### 2. Query 类型表现差异

| 类型 | 平均 Recall@5 | 表现 |
|------|--------------|------|
| 精确匹配型（"火锅店"、"理发店"） | 1.000 | ✅ 全部命中 |
| 中等语义型（"日料店门头设计"、"喝咖啡的地方"） | 0.500–1.000 | ⚠️ 部分命中 |
| 抽象语义型（"温暖的店铺外观"） | 0.000 | ❌ 全部失败 |
| 短 query 型（"吃饭"、"买东西"） | 0.000 | ❌ 全部失败 |
| 跨领域型（"高端日料餐厅"） | 0.500–1.000 | ⚠️ 因 query 而异 |

#### 3. 失败案例分析

**q007 "温暖的店铺外观"**（Recall=0）：
- 原因：query 过于抽象，没有具体行业/品类/实体词。BGE 对纯情绪/氛围描述缺乏分辨力。
- 检索结果偏向"建材"类目（防水保温、户外用品），说明模型将 "温暖" 映射到了物理属性而非情感属性。

**q022 "吃饭的地方"**（Recall=0）：
- 原因：query 太泛，覆盖几十个餐饮子类目。标注的 "家常菜馆" 和 "中式快餐店" 被其他同级别类目挤出了 top-5。

**q024 "买东西"**（Recall=0）：
- 原因同上，覆盖 138 个零售类目。标注的 "综合超市"（id=74）和 "社区超市"（id=75）排在 77、92、93、98 之后。

#### 4. 查询融合在什么场景可能有效

尽管本实验显示融合总体劣于单向量，但在特定场景下融合策略有价值：

- **结构化查询**：当输入是 "行业为餐饮 风格为小清新 木质招牌" 这种带显式标签的格式时，规则提取 + 加权融合可以精确匹配行业和风格字段。
- **LLM 改写 query**：用 LLM 将自然语言转换为 `{industry, style, entity}` 三元组再进行融合检索，可能比纯规则提取更鲁棒。
- **更大规模数据**：当类目数量增长到数千时，单向量检索的 top-k 召回率会下降，此时 reranker 或结构化过滤能提供增益。

### 下一步调优方向

1. **Reranker**：在单向量 top-20 基础上接入 `bge-reranker-v2-m3` cross-encoder 精排，预期 Recall@5 提升到 0.80+
2. **LLM 改写 query**：对抽象/短 query 进行 LLM 扩展（如 "吃饭的地方" → "中式快餐店 家常菜馆 餐厅"），提升 embedding 匹配精度
3. **混合检索**：BM25 关键词匹配 + 向量语义匹配的加权组合，覆盖精确关键词和语义模糊两种场景
4. **领域微调**：用门店招牌领域的 query-类目对 fine-tune embedding 模型
5. **增大标注集**：30 条 query 的统计波动较大，扩大到 50-100 条后指标更可靠

### 复现步骤

```bash
conda create -n rag-eval python=3.11 -y && conda activate rag-eval
pip install -r requirements.txt
python -m src.cli index --categories data/categories.json
python -m src.cli evaluate --queries data/queries.json --qrels data/qrels.json -v
python experiments/baseline_vs_fusion.py
```

## 与 ComfyUI-QING 的关系

```
ComfyUI-QING/nodes/data/               rag-evaluation/src/
├── Category_Vector_Matcher.py    →    retriever.py     (核心匹配逻辑)
├── _embedding_utils.py           →    embedding.py     (模型加载+编码)
├── Convert_data_vectors.py       →    indexer.py       (索引构建)
└── config/
    vector_matcher_rules.json.example → query_parser.py (规则解析)
```

提取而非重写——核心算法一致，去掉 ComfyUI 运行时依赖。两套系统可独立运行。
