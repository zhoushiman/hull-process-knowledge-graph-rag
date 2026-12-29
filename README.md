# 船体总装工艺知识图谱与智能问答

**Ship Hull Assembly · Knowledge Graph & KG-RAG**  
从船体总装工艺文本中抽取「实体—关系—实体」三元组，存入图数据库结构，并用关键词召回的三元组作为 prompt 证据驱动问答。

这是一个**小规模、可追溯的原型**：只处理船体总装这一章的 10 节，共保留 76 条抽取结果、98 个实体。仓库同时保留原始结果中的 OCR 错字与关系方向噪声，不用人工改写过的“干净数据”冒充模型效果。

![离线知识图谱检索演示](docs/demo.png)

> 上图来自仓库的离线检索演示：可以查看图谱、输入工艺问题并查看命中的实体和原始证据三元组。离线演示**不调用大模型**，也不把规则命中的证据当成生成答案。

## 项目做了什么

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

- **领域本体**：设计 13 类实体、10 类候选关系，覆盖分段/基准线/支承装置、吊装/测量/调整工具、定位/画线/焊接/装配方法、公差/尺寸/质量标准。
- **抽取流水线**：四个角色共享同一个 openPangu-7B 模型实例，以不同提示和规则完成抽取、校验、合并、澄清；不是一个独立的模型集群。
- **知识存储**：原始结果保存为 [三元组 JSON](data/kg_triples_multi_agent.json)，并附 [Neo4j Cypher 导入脚本](data/import_chapter6.cypher)（98 条节点语句 + 76 条关系语句）。
- **KG-RAG**：用 jieba 关键词重叠检索实体，取相关三元组作为证据，拼接强约束 prompt 交给 openPangu。**不是向量检索或 GraphRAG，也没有多跳推理。**

## 原始运行记录

原始实验环境：华为昇腾 NPU、openPangu-Embedded-7B-V1.1、PyTorch 2.5.1、torch_npu 2.5.1.post1、transformers 4.53.2。

| 阶段 | 原始记录 |
|---|---:|
| 输入范围 | 第六章船体总装配，10 节，19,989 字符 |
| ExtractAgent | 80 条候选三元组 |
| ValidateAgent | 76 条保留，过滤 4 条（5%） |
| MergeAgent | 76 条去重后（该次没有跨块重复可合并） |
| QueryAgent | 阈值 0.3，未触发低置信度澄清 |
| 最终图谱 | 76 条三元组，98 个实体，6 种实际关系标签 |

关系分布：`composes` 31、`uses` 21、`requires` 7、`connects_to` 7、`located_at` 5、`performs` 5。

### 原始小样本人工标注

| 方案 | 三元组数 | 精确率（原始标注） | 耗时 |
|---|---:|---:|---:|
| A：整章一次输入，单模型 | 87 | 68.5% | 10 分钟 |
| B：按节切分，单模型 | 80 | 71.2% | 12 分钟 |
| C：按节切分 + 多智能体流水线 | 76 | 85.1% | 15 分钟 |

**这些数字如何理解：**这是原始实验中对每条方案抽取结果按一定比例抽样、由作者对照原文逐条判断是否正确得到的**精确率**；是单次、小样本、单标注者结果，没有报告独立双标注一致性、置信区间、召回率或重复实验，也不是问答准确率。本仓库没有重新调用模型复测，因此不把它当成可复现的 SOTA 指标。

## 原始可视化

![原始抽取图谱局部，未做术语清洗](docs/original_graph.png)

图中保留了原始输出。可以看到 OCR 错字（如把「焊接电源设备」误识别成「煤接电源设备」）、部分关系方向或语义不合理等问题；数据未人工修订，适合用来做错误分析与下一轮改进。

## 直接体验：零依赖离线演示

只需要 Python 3.10+，不用安装依赖、不用 Neo4j、不用大模型或 GPU。

```powershell
python demo\demo_server.py
```

打开 <http://127.0.0.1:18200>。页面包含：

- 用 Canvas 绘制 98 个实体节点和 76 条关系边的力导向图；
- 预设工艺问题，例如「激光经纬仪有什么用途？」「船台上的墩木有什么作用？」；
- 实体命中结果 + 最多 10 条证据三元组，同时在图上高亮相关节点与边；
- 明确标注“离线检索证据、不生成答案”，不会把无证据问题编一个答案。

也可以在命令行查询：

```powershell
python -m hullkg.cli "激光经纬仪有什么用途？"
python -m hullkg.cli --stats
```

离线演示使用字符 n-gram 作为 jieba 不可用时的回退，并按置信度排序证据；原始实验直接基于 jieba 分词并按三元组原始顺序召回。二者都只做实体/证据检索，不改变图谱。

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖：原始数据哈希未变、76 条去重、98 个实体、关系分布、Cypher 的 174 条语句计数、检索命中与证据可追溯、未知问题不编造、prompt 约束、JSON 解析与规则校验等。当前整理版的 16 项测试通过。

## 用 Neo4j 查看图谱

将 [import_chapter6.cypher](data/import_chapter6.cypher) 内容粘贴到 Neo4j Browser，或使用 `cypher-shell` 导入。脚本用 `MERGE` 创建 `:Entity {name: ...}` 节点与关系，避免重复节点。可在 Browser 里运行例如：

```cypher
MATCH p=()-[r:uses]->(n:Entity {name:'激光经纬仪'}) RETURN p;
```

## openPangu 复现入口

[notebooks/openpangu_extraction_and_rag.ipynb](notebooks/openpangu_extraction_and_rag.ipynb) 是公开整理过的实验笔记：

- 清除了个人路径和操作系统输出，不包含模型权重、原始教材全文或密钥；
- 修复原记录中的 `ENTITY_TYPES` / `RELATION_TYPES` 名称不一致、设备编号不一致、`generate()` 的清理代码位于 `return` 之后不可达等问题；
- 需要自备合法访问的模型与语料，并通过 `OPENPANGU_MODEL_PATH`、`HULL_CORPUS_PATH` 配置。代码使用昇腾 NPU 路径，未在本次公开整理中重新跑完完整抽取；离线检索演示不依赖它。

`hullkg/pipeline.py` 把提示词构造、JSON 解析、规则校验、实体归一、合并抽成纯 Python 可测单元；`hullkg/prompting.py` 生成有证据约束的 prompt，但不会在无模型时伪造自然语言回答。

## 已知局限

1. **数据噪声**：原始 76 条结果仍有 OCR 错字和关系方向问题；不能当成已校对的生产工艺知识库。
2. **规模小**：只覆盖第六章，不是全书本体，也没有材料牌号、焊接电流等细粒度参数。
3. **Schema drift（模式偏移）**：提示词列了 10 类候选关系，实际输出却是 6 类关系，部分关系如 `performs`、`located_at` 不在原提示清单中。说明原记录的规则校验没有形成严格的提示词白名单闭环；清理版代码将其显式标注，而不是掩盖。
4. **角色不是独立模型**：四个 Agent 共享同一个模型，属于单模型多提示 + 规则后处理，不能宣称异构多智能体协同。
5. **检索简单**：jieba 关键词重叠对同义表达和多跳问题无能为力；没有向量索引，也没有问答准确率/召回率评测。
6. **生成依赖闭源权重与硬件**：仓库只保留实验代码与已有结果，模型权重（原始记录约 16 GB）和原始教材全文不分发。

## 仓库结构

```text
hull-process-knowledge-graph-rag/
├─ data/
│  ├─ kg_triples_multi_agent.json    # 原始 76 条抽取结果，未改
│  └─ import_chapter6.cypher         # Neo4j 导入脚本
├─ hullkg/
│  ├─ data.py                        # 数据加载、统计
│  ├─ retrieval.py                   # 无 LLM 的实体/三元组检索
│  ├─ prompting.py                   # 证据格式、有约束 prompt
│  ├─ pipeline.py                    # 可选抽取流水线纯 Python 部分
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

领域语料来自《中级船体装配工工艺学》第六章。仓库不附带教材全文，仅保存用于研究演示的少量结构化抽取记录；原书权利归权利人。代码可用于学习、复核与改进，但公开的抽取结果不是经过现场工艺专家审核的施工依据。

---

制作整理：周诗漫 · 2026
