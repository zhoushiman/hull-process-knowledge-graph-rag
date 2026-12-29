# 船体总装工艺知识图谱与智能问答

**Ship Hull Assembly · Knowledge Graph & KG-RAG**  
从船体总装工艺文本中抽取「实体—关系—实体」三元组，存入图数据库结构，并用检索到的三元组作为证据，交给大模型进行有依据的问答。

围绕船体总装场景，项目完成了从工艺文本清洗、分层切分、本体约束抽取、规则校验、实体归一与合并，到 Neo4j 存储、交互式图谱浏览和 KG-RAG 检索的完整实验链路。原始抽取共 76 条，经保守清洗后以 **53 条可信三元组、72 个实体**作为默认检索知识库；同时保留原始数据用于追溯，并提供基于本地 BGE 中文模型的语义证据检索、阈值拒答与关键词回退。

> 当前定位为小规模、可追溯的研究型原型：保留原始抽取结果，包括 OCR 错字与部分关系偏差；这些真实样本也是后续做错误分析和检索评测的基础。

![离线知识图谱检索演示](docs/demo.png)

## 主要实现

```mermaid
flowchart LR
    A[船体总装工艺文本<br/>第六章 · 10 节] --> B[清洗 · 正文截取<br/>按章 / 节切分]
    B --> C[ExtractAgent<br/>openPangu-Embedded-7B]
    C --> D[ValidateAgent<br/>非空 · 长度 · 关系类型<br/>自反 · 置信度]
    D --> E[MergeAgent<br/>实体名归一 · 三元组去重]
    E --> F[QueryAgent<br/>低置信度时澄清]
    F --> G[(原始 JSON 76 条<br/>清洗版 53 条 + Neo4j)]
    G --> H[本地 BGE 向量检索<br/>三元组 Top-5]
    H --> I{Top-1 相似度 >= 0.67?}
    I -->|否| K[证据不足 · 不返回证据]
    I -->|是| J[OpenPangu 生成<br/>有证据约束的回答]
```

- **领域本体**：设计 13 类实体、10 类候选关系，覆盖分段、基准线、支承装置、吊装/测量/调整工具、定位/画线/焊接/装配方法、公差/尺寸/质量标准。
- **抽取流水线**：四个角色共享同一个 openPangu-7B 实例，通过不同提示与规则完成抽取、校验、合并和低置信度澄清，属于单模型多提示 + 规则后处理。
- **知识存储**：[原始抽取 JSON](data/kg_triples_multi_agent.json) 保留 76 条历史结果；[清洗版 JSON](data/kg_triples_reviewed.json) 提供 53 条默认检索证据；[Neo4j Cypher 脚本](data/import_chapter6.cypher) 包含原始 98 条节点语句与 76 条关系语句，可直接导入 Browser。
- **KG-RAG**：默认将问题与清洗版 53 条三元组分别编码为 512 维向量，按余弦相似度取 Top-5 证据；Top-1 低于 0.67 时返回“证据不足”，不交给模型硬答；模型或索引缺失时自动回退 jieba 关键词检索。

## 原始实验记录

原始环境：华为昇腾 NPU、openPangu-Embedded-7B-V1.1、PyTorch 2.5.1、torch_npu 2.5.1.post1、transformers 4.53.2。

| 阶段 | 原始运行结果 |
|---|---:|
| 输入范围 | 第六章船体总装配，10 节，19,989 字符 |
| ExtractAgent | 80 条候选三元组 |
| ValidateAgent | 76 条保留，过滤 4 条（5%） |
| MergeAgent | 76 条去重后（该次无跨块重复） |
| QueryAgent | 阈值 0.3，未触发低置信度澄清 |
| 最终图谱 | 76 条三元组，98 个实体，6 种实际关系标签 |

实际关系分布：`composes` 31、`uses` 21、`requires` 7、`connects_to` 7、`located_at` 5、`performs` 5。

### 小样本对比记录

| 方案 | 三元组数 | 精确率（人工抽样标注） | 耗时 |
|---|---:|---:|---:|
| A：整章一次输入，单模型 | 87 | 68.5% | 10 分钟 |
| B：按节切分，单模型 | 80 | 71.2% | 12 分钟 |
| C：按节切分 + 多智能体流水线 | 76 | 85.1% | 15 分钟 |

该精确率来自原始实验的抽样人工判断，用于比较不同抽取策略。样本量较小、标注者单一，且未测召回率与问答准确率。

## 向量检索升级与实测

原版用 jieba 做词面匹配，同义改写时召回有限。升级版采用三元组级语义检索：

1. 将每条三元组按中文关系模板转成一句话，例如 `船台中心线 使用 激光经纬仪。`；
2. 使用 `BAAI/bge-small-zh-v1.5` 在 CPU 上编码为归一化向量，生成 53 × 512 的本地索引；
3. 查询问题使用同一模型编码，以点积计算余弦相似度并返回 Top-5；
4. Top-1 相似度低于 `0.67` 时判为证据不足，不把低相关三元组交给大模型。

`data/vector_index/manifest.json` 记录模型配置哈希、原始三元组哈希、索引哈希、向量数与维度；每次加载时校验，数据或模型变化后不会误用旧索引。

### 30 题对照评测

评测集包含 10 条精确问法、12 条同义改写、8 条知识库无法回答的问题。标准答案是人工标注的原始三元组下标。

| 检索方案 | Hit@1 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| 关键词检索 | 0.0909 | 0.5530 | 0.2667 |
| **本地向量检索** | **0.9545** | **0.9621** | **0.9773** |
| 等权 RRF 混合 | 0.4091 | 0.9167 | 0.6515 |

- 同义改写题上，关键词 Recall@5 为 0.3472、MRR@5 为 0.1069；向量检索分别为 **0.9306、0.9583**。
- 精确问法上，向量 Recall@5 为 **1.0000**，关键词为 0.8000。
- 等权 RRF 会放大关键词错误 Top-1，整体指标低于纯向量，因此当前默认只用向量排序；关键词保留为无模型时的回退方案。

拒答阈值对比：

| 阈值 | 可答题覆盖率 | 无答案题误放行率 |
|---:|---:|---:|
| 0.60 | 100% | 12.5% |
| 0.65 | 95.5% | 12.5% |
| **0.67** | **86.4%** | **0%** |

清洗后选择更重视可靠性的 `0.67`：22 条可答题中 19 条通过门槛，8 条无答案题全部拒答；被拒的正常题包括 P05（0.6295）、P03（0.6680）、E09（0.6692），U02（0.6668）与后两者非常接近。阈值来自 30 题开发集，边界仍脆，需要更多独立样本校准；若业务更重覆盖率，可放宽到 0.65（95.5% 覆盖，但 12.5% 误放行）。

## 快速体验：本地语义检索演示

需要 Python 3.10+，无需 GPU、Neo4j 或大语言模型。向量模型约 183 MB，不随仓库分发；下载到项目 `models` 目录即可，该目录已被 `.gitignore` 忽略。

```powershell
pip install -r requirements-optional.txt
modelscope download --model BAAI/bge-small-zh-v1.5 --local_dir models\bge-small-zh-v1.5
```

```powershell
python demo\demo_server.py
```

打开 <http://127.0.0.1:18200>：

- 力导向图展示清洗版 72 个实体节点和 53 条关系边；
- 默认使用本地向量检索，显示相似度、命中实体与三元组证据；证据不足时明确提示；
- 图上同步高亮相关实体和关系，便于讲解检索路径；
- 预设问题包括「激光经纬仪有什么用途？」「船台上的墩木有什么作用？」等。

如模型或向量依赖不可用，演示会自动回退到原关键词检索并显示当前模式，HTTP 页面仍可运行。

![原始抽取图谱局部，未做术语清洗](docs/original_graph.png)

上图为原始输出，保留了 OCR 错字（如「煤接电源设备」）和关系方向噪声，可用于后续错误分析。

也可以在命令行查看证据：

```powershell
python -m hullkg.cli "激光经纬仪有什么用途？"
python -m hullkg.cli "火星土壤的pH值是多少？"
python -m hullkg.cli "激光经纬仪有什么用途？" --retriever keyword --top-k 3
python -m hullkg.cli --stats
```

命令行默认 `--retriever auto`：优先使用本地向量，模型或索引不可用时回退关键词；`--retriever vector` 强制向量，`--retriever keyword` 强制原方案。`--min-score` 可调整拒答阈值，`--top-k` 控制证据条数。离线模式只返回知识库已有三元组，不生成自然语言答案。

## 测试与验证

```powershell
python -m unittest discover -s tests -v
```

当前测试覆盖原始数据、检索、prompt、Notebook 输出保护，以及向量相似度排序、证据字段、阈值放行与拒答、空问题、缺失索引回退原因等。真实模型指标由 `scripts/evaluate_retrieval.py` 在 30 题评测集上复现，结果明细保存在 `data/retrieval_eval_results.json`。

```powershell
python scripts\build_vector_index.py
python scripts\evaluate_retrieval.py
```

本地模型无需重新训练。修改三元组后需重新构建索引；脚本会核对数据哈希、模型配置哈希与索引哈希，避免误用旧向量。

## 用 Neo4j 查看图谱

将 [import_chapter6.cypher](data/import_chapter6.cypher) 内容粘贴到 Neo4j Browser，或使用 `cypher-shell` 导入。脚本用 `MERGE` 创建 `:Entity {name: ...}` 节点与关系。

```cypher
MATCH p=()-[r:uses]->(n:Entity {name:'激光经纬仪'}) RETURN p;
```

## openPangu 实验入口

[notebooks/openpangu_extraction_and_rag.ipynb](notebooks/openpangu_extraction_and_rag.ipynb) 保留了公开整理后的实验代码：

- 提示词构造、JSON 解析、规则校验、实体归一、合并由 `hullkg/pipeline.py` 提供；
- `hullkg/prompting.py` 负责证据格式化与有约束的问答 prompt；
- 已修复原记录中的变量名不一致、设备编号不一致、`generate()` 清理代码不可达等问题；
- 需要自备模型权重与合法语料，通过 `OPENPANGU_MODEL_PATH`、`HULL_CORPUS_PATH` 配置。

> 中文语料与模型权重不随仓库分发。重新执行抽取 notebook 时，复现结果会另存到 `data/kg_triples_reproduced.json`，原始的 `data/kg_triples_multi_agent.json` 保持不变，便于对照和回溯。

## 当前范围与后续

- **数据质量**：原始 76 条结果已逐条做保守审核：52 条保留、1 条修正、23 条隔离待原文复核，形成 53 条默认检索数据。隔离主要来自 OCR 名称不确定或关系类型与实体语义明显不匹配；当前没有教材原文，未凭猜测补写新名称。
- **抽取范围**：仅覆盖第六章，本体尚未包含材料牌号、焊接电流等细粒度参数；四种角色共用同一模型，不是异构多智能体。
- **Schema**：提示词列出 10 类关系，实际结果使用 6 类标签，其中 `performs`、`located_at` 不在原提示清单内；清理版代码已显式记录这一差异。
- **检索能力**：已实现本地向量主检索、阈值拒答与关键词回退；当前为单跳三元组召回，尚未实现多跳推理，生成答案的质量也需单独评测。
- **下一步**：清洗 OCR 术语并重新校对三元组，扩充评测集与独立验证阈值；对多证据问题研究同实体证据扩展或重排，再决定是否引入经过交叉验证的加权混合。

## 仓库结构

```text
hull-process-knowledge-graph-rag/
├─ data/
│  ├─ kg_triples_multi_agent.json    # 原始 76 条抽取结果，未改
│  ├─ import_chapter6.cypher         # Neo4j 导入脚本
│  ├─ retrieval_eval.json            # 30题检索评测集与人工标准证据
│  ├─ retrieval_eval_results.json    # 三种检索方案的逐题结果
│  ├─ kg_triples_reviewed.json       # 保守清洗版53条（默认检索数据）
│  ├─ curation/review_sheet.csv      # 76条逐条审核结论
│  ├─ curation/cleaning_report.json  # 数量、哈希、修正与隔离记录
│  └─ vector_index/                  # 53×512 向量、文本映射、manifest
├─ hullkg/
│  ├─ data.py                        # 数据加载、统计
│  ├─ retrieval.py                   # 原关键词实体/证据检索
│  ├─ vector_retrieval.py            # 本地BGE向量检索、阈值拒答、回退入口
│  ├─ prompting.py                   # 证据格式、有约束 prompt
│  ├─ pipeline.py                    # 抽取流水线纯 Python 部分
│  └─ cli.py                         # 命令行检索
├─ demo/
│  ├─ demo_server.py                 # 标准库 HTTP 服务
│  └─ index.html                     # 离线图谱与证据界面
├─ scripts/
│  ├─ build_vector_index.py          # 编码三元组、生成manifest
│  ├─ query_vector_index.py          # 单条查询诊断
│  └─ evaluate_retrieval.py          # 关键词/向量/混合对照评测
├─ notebooks/openpangu_extraction_and_rag.ipynb
├─ tests/
│  ├─ test_kg.py
│  └─ test_vector_retrieval.py
├─ models/                           # 本地BGE模型（被gitignore，不随仓库分发）
├─ docs/original_graph.png
├─ docs/demo.png
├─ requirements-optional.txt
└─ README.md
```

## 数据来源与使用边界

领域语料来自《中级船体装配工工艺学》第六章。仓库不附带教材全文，仅保存用于研究演示的结构化抽取记录；原书权利归权利人。代码可用于学习、复核与改进，抽取结果尚不作为施工依据。

---

作者：周诗漫 · 2026
