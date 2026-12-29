# 船体总装工艺知识图谱与智能问答

**Ship Hull Assembly · Knowledge Graph & KG-RAG**  
从船体总装工艺文本中抽取「实体—关系—实体」三元组，存入图数据库结构，并用检索到的三元组作为证据，交给大模型进行有依据的问答。

围绕船体总装场景，项目完成了从工艺文本清洗、分层切分、本体约束抽取、规则校验、实体归一与合并，到 Neo4j 存储、交互式图谱浏览和 KG-RAG 检索的完整实验链路。当前数据集包括 **76 条三元组、98 个实体**，并提供零依赖的离线检索演示。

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
    F --> G[(JSON 76 条<br/>Neo4j 图)]
    G --> H[关键词实体召回<br/>Top-5 实体]
    H --> I[关联三元组<br/>最多 10 条证据]
    I --> J[OpenPangu 生成<br/>有证据约束的回答]
```

- **领域本体**：设计 13 类实体、10 类候选关系，覆盖分段、基准线、支承装置、吊装/测量/调整工具、定位/画线/焊接/装配方法、公差/尺寸/质量标准。
- **抽取流水线**：四个角色共享同一个 openPangu-7B 实例，通过不同提示与规则完成抽取、校验、合并和低置信度澄清，属于单模型多提示 + 规则后处理。
- **知识存储**：[三元组 JSON](data/kg_triples_multi_agent.json) 保存原始抽取结果；[Neo4j Cypher 脚本](data/import_chapter6.cypher) 包含 98 条节点语句与 76 条关系语句，可直接导入 Browser。
- **KG-RAG**：jieba 关键词重叠检索实体，取相关三元组作为证据，拼接受约束的 prompt 交给 openPangu；保留证据编号与置信度，方便追溯。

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

## 快速体验：零依赖离线演示

只需要 Python 3.10+，无需安装依赖、Neo4j、大模型或 GPU。

```powershell
python demo\demo_server.py
```

打开 <http://127.0.0.1:18200>：

- 力导向图展示 98 个实体节点和 76 条关系边；
- 可输入工艺问题，查看命中的实体与原始三元组证据；
- 图上同步高亮相关实体和关系，便于讲解检索路径；
- 预设问题包括「激光经纬仪有什么用途？」「船台上的墩木有什么作用？」等。

![原始抽取图谱局部，未做术语清洗](docs/original_graph.png)

上图为原始输出，保留了 OCR 错字（如「煤接电源设备」）和关系方向噪声，可用于后续错误分析。

也可以在命令行查看证据：

```powershell
python -m hullkg.cli "激光经纬仪有什么用途？"
python -m hullkg.cli --stats
```

离线模式只返回知识库已有三元组，不生成自然语言答案；jieba 不可用时使用字符 n-gram 作为回退。

## 测试与验证

```powershell
python -m unittest discover -s tests -v
```

当前 17 项测试通过，覆盖：原始数据哈希、76 条去重、98 个实体、关系分布、Cypher 的 174 条语句计数、检索命中与证据可追溯、未知问题不编造、prompt 约束、JSON 解析与规则校验，以及 Notebook 输出路径保护。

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

- **数据质量**：原始 76 条结果含 OCR 错字、关系方向与语义偏差，适合做错误分析，不是已经工艺专家审核的生产知识库。
- **抽取范围**：仅覆盖第六章，本体尚未包含材料牌号、焊接电流等细粒度参数；四种角色共用同一模型，不是异构多智能体。
- **Schema**：提示词列出 10 类关系，实际结果使用 6 类标签，其中 `performs`、`located_at` 不在原提示清单内；清理版代码已显式记录这一差异。
- **检索能力**：当前是关键词实体召回，尚未实现向量检索或多跳推理，也没有问答准确率评测。
- **下一步**：先用小规模中文向量模型（如本地 `bge-small-zh-v1.5`）做三元组级语义召回，与关键词检索组成混合召回，并用改写问题集比较 Recall@5；同时清理 OCR 术语、补充人工校对与独立评测。

## 仓库结构

```text
hull-process-knowledge-graph-rag/
├─ data/
│  ├─ kg_triples_multi_agent.json    # 原始 76 条抽取结果，未改
│  └─ import_chapter6.cypher         # Neo4j 导入脚本
├─ hullkg/
│  ├─ data.py                        # 数据加载、统计
│  ├─ retrieval.py                   # 无大模型的实体/证据检索
│  ├─ prompting.py                   # 证据格式、有约束 prompt
│  ├─ pipeline.py                    # 抽取流水线纯 Python 部分
│  └─ cli.py                         # 命令行检索
├─ demo/
│  ├─ demo_server.py                 # 标准库 HTTP 服务
│  └─ index.html                     # 离线图谱与证据界面
├─ notebooks/openpangu_extraction_and_rag.ipynb
├─ tests/test_kg.py
├─ docs/original_graph.png
├─ docs/demo.png
├─ requirements-optional.txt
└─ README.md
```

## 数据来源与使用边界

领域语料来自《中级船体装配工工艺学》第六章。仓库不附带教材全文，仅保存用于研究演示的结构化抽取记录；原书权利归权利人。代码可用于学习、复核与改进，抽取结果尚不作为施工依据。

---

作者：周诗漫 · 2026
