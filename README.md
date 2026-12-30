# 船体总装工艺知识图谱与智能问答

**Ship Hull Assembly · Knowledge Graph & KG-RAG**  
从船体总装工艺文本中抽取「实体—关系—实体」三元组，存入图数据库结构，并用检索到的三元组作为证据，交给大模型进行有依据的问答。

围绕船体总装场景，项目完成了从工艺文本清洗、分层切分、本体约束抽取、规则校验、实体归一与合并，到 Neo4j 存储、交互式图谱浏览和 KG-RAG 问答的完整实验链路。原始抽取共 76 条，经语义清洗和教材原文复核后，以 **69 条可信三元组、91 个实体**作为默认检索知识库；检索使用本地 BGE 中文模型并设阈值拒答，证据充分时可调用 openPangu-2.1-Pro 生成带引用回答。

![知识图谱检索与 AI 回答演示](docs/demo.png)

## 核心指标速览

| 维度 | 结果 | 口径说明 |
|---|---:|---|
| 正式知识库 | **69 条三元组 / 91 个实体** | 76 条原始抽取中 46 条原样保留、23 条修正、7 条隔离，逐条对照原书页码与原句 |
| 向量检索（30 题） | **Hit@1 = 90.9%**（关键词 9.1%） | 本地 BGE `bge-small-zh-v1.5`（512 维）Top-5；含 10 精确、12 同义改写、8 无答案 |
| 无答案拒答 | **8 / 8 拒答，误放行 0** | Top-1 相似度阈值 `0.67`，低于阈值直接拒答、不调用大模型 |
| 端到端生成 | **18 / 18 生成带引用回答** | 引用编号格式有效率 100%；引用证据命中率 34/34（100%），回答正文人工核对无冲突 |
| 自动化测试 | **55 项全部通过** | 纯标准库离线可跑，覆盖协议、重试去重、检索拒答、引用校验与密钥脱敏 |

**三组数字的关系**：**76 条**是早期 10 节文本抽取合并后的原始结果；**69 条**是逐条对照原书复核后的正式知识库（本仓库默认数据集）；**402 条**是用四角色 Agent 在整章文本上重新抽取并去重得到的候选池（未逐条人工复核，作为候选扩充池单独保存，不参与正式问答）。

**零依赖先跑起来看效果**：克隆后无需 `pip install` 任何包，直接执行下面命令即可在浏览器查看图谱与关键词检索（Python 3.10+）：

```powershell
python demo\demo_server.py
# 浏览器打开 http://127.0.0.1:18200

# 命令行离线检索证据（同样零依赖）
python -m hullkg.cli "激光经纬仪有什么用途？"
python -m hullkg.cli --stats
```

开启本地 BGE 向量检索与 AI 回答的步骤见下文「快速体验」。

## 主要实现

```mermaid
flowchart LR
    A[船体总装工艺文本<br/>第六章 · 10 节] --> B[清洗 · 正文截取<br/>按章 / 节切分]
    B --> C[ExtractAgent<br/>openPangu-Embedded-7B]
    C --> D[ValidateAgent<br/>非空 · 长度 · 关系类型<br/>自反 · 置信度]
    D --> E[MergeAgent<br/>实体名归一 · 三元组去重]
    E --> F[QueryAgent<br/>低置信度时澄清]
    F --> G[(原始 JSON 76 条<br/>复核版 69 条 + Neo4j)]
    G --> H[本地 BGE 向量检索<br/>三元组 Top-5]
    H --> I{Top-1 相似度 >= 0.67?}
    I -->|否| K[证据不足 · 不返回证据]
    I -->|是| J[openPangu-2.1-Pro 生成<br/>带引用回答]
```

- **领域本体**：设计 13 类实体、10 类候选关系，覆盖分段、基准线、支承装置、吊装/测量/调整工具、定位/画线/焊接/装配方法、公差/尺寸/质量标准。
- **原始抽取流水线**：公开的原始实验记录中，四个角色共享同一个 openPangu-7B 实例，按固定顺序完成抽取、校验、合并和低置信度澄清，属于单模型多提示 + 规则后处理。
- **多角色 Agent 协作**：新增 [agents.py](hullkg/agents.py) 与 [MaaS 客户端](hullkg/llm.py)。Extractor、Validator、Merger、Query 四个独立 Agent 持有各自的 inbox/outbox 状态，通过消息协议协作；抽取或校验失败时，Validator 将具体问题退回 Extractor，最多重试 2 次，全过程写入 JSONL 协作日志。
- **知识存储**：[原始抽取 JSON](data/kg_triples_multi_agent.json) 保留 76 条历史结果；[复核版 JSON](data/kg_triples_reviewed.json) 提供 69 条默认检索证据；[Neo4j Cypher 脚本](data/import_chapter6.cypher) 包含原始 98 条节点语句与 76 条关系语句，可直接导入 Browser。
- **KG-RAG**：默认将问题与复核版 69 条三元组分别编码为 512 维向量，按余弦相似度取 Top-5 证据；Top-1 低于 0.67 时返回“证据不足”，不调用模型；检索通过时 CLI `--answer`/Demo 的“AI 回答”调用 `openPangu-2.1-Pro`，仅依据证据生成带引用回答；向量模型或索引缺失时证据检索自动回退 jieba 关键词。
- **数据复核**：对照《中级船体装配工工艺学》第六章扫描原文，逐条核对原隔离记录，并将可确认的 OCR 名称、关系类型、方向和若干原保留项错误写入可追溯审核表。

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
2. 使用 `BAAI/bge-small-zh-v1.5` 在 CPU 上编码为归一化向量，生成 69 × 512 的本地索引；
3. 查询问题使用同一模型编码，以点积计算余弦相似度并返回 Top-5；
4. Top-1 相似度低于 `0.67` 时判为证据不足，不把低相关三元组交给大模型。

`data/vector_index/manifest.json` 记录模型配置哈希、原始三元组哈希、索引哈希、向量数与维度；每次加载时校验，数据或模型变化后不会误用旧索引。

### 30 题对照评测

评测集包含 10 条精确问法、12 条同义改写、8 条知识库无法回答的问题。标准答案使用稳定的 `triple_id`，并在数据修正后按同一条目核对；`P09` 随原文把“艇体”更正为“船尾”，仍保留同义改写问法。

| 检索方案 | Hit@1 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| 关键词检索 | 0.0909 | 0.6212 | 0.2750 |
| **本地向量检索** | **0.9091** | **0.9091** | **0.9242** |
| 等权 RRF 混合 | 0.5455 | 0.9091 | 0.7273 |

- 同义改写题上，关键词 Recall@5 为 0.4861、MRR@5 为 0.1292；向量检索分别为 **0.8472、0.8611**。
- 精确问法上，向量 Recall@5 为 **0.9833**，关键词为 0.7833。
- 等权 RRF 会放大关键词错误 Top-1，整体指标低于纯向量，因此当前默认只用向量排序；关键词保留为无模型时的回退方案。

复核后的指标低于上一版，不是索引退化：`E01` 恢复了被隔离的 `T0074` 后，正确证据共有 6 条，Top-5 最多命中 5 条；`P09` 使用教材正确术语“船尾”的同义改写，而向量没有召回“艉部”的两条证据。这两项都是真实检索边界。关键词检索则因术语修正后词面更一致，Recall@5 从 0.5530 升至 0.6212。

拒答阈值对比：

| 阈值 | 可答题覆盖率 | 无答案题误放行率 |
|---:|---:|---:|
| 0.60 | 100% | 37.5% |
| 0.65 | 90.9% | 12.5% |
| **0.67** | **81.8%** | **0%** |

复核后继续选择更重视可靠性的 `0.67`：22 条可答题中 18 条通过门槛，8 条无答案题全部拒答；被拒的正常题包括 P09（0.6487）、P05（0.6295）、P03（0.6680）、E09（0.6692），无答案题最高为 U02（0.6668）。P03 与 U02 只差约 0.0012，边界仍脆，需要更多独立样本校准；若业务更重覆盖率，可放宽到 0.65（90.9% 覆盖，但 12.5% 误放行）。

## 端到端问答：BGE 检索 + openPangu-2.1-Pro

问答链路由 [rag_answer.py](hullkg/rag_answer.py) 接在向量检索之后：

1. 问题编码后在复核版 69 条知识上取 Top-5 证据；
2. Top-1 低于 `0.67` 时直接返回证据不足，**不调用 MaaS 模型**；
3. 通过阈值时，将原问题和编号后的证据送入 `openPangu-2.1-Pro`（关闭深度思考）；模型只能依据证据作答，并用 `[1]`、`[2]` 等编号引用证据；
4. 响应保留证据、引用编号和生成元数据，引用编号越界会被显式标记。

### 30 题端到端实测

用 [evaluate_rag_answer.py](scripts/evaluate_rag_answer.py) 在原有 30 题上真实调用 MaaS openPangu，逐题明细保存在 [rag_answer_eval_results.json](data/rag_answer_eval_results.json)。

| 指标 | 实测结果 |
|---|---:|
| 可答题：检索通过阈值 | 18 / 22（81.82%） |
| 可答题：生成带引用回答 | 18 / 22（81.82%） |
| 通过阈值后的回答生成率 | 18 / 18（100%） |
| 回答引用格式有效 | 18 / 18（100%） |
| 引用证据命中率（所引三元组均在标注证据集内） | 34 / 34（100%） |
| 无答案题：拒答且不调用模型 | 8 / 8（误触发 0） |
| 真实模型调用 | 18 次 |
| Token | 5,533 输入 + 632 输出 = 6,165 |
| 生成耗时 | 合计 24.74 秒 |
| 按官方标价估算费用 | 约 ¥0.0064 |

引用证据命中率衡量所引三元组编号是否属于该题标注证据集合；18 条回答正文亦逐条对照引用三元组人工复核，未发现与证据冲突的事实表述。4 条可答题（E09、P03、P05、P09）低于检索阈值，按保守策略未生成答案。模型曾对同义问法过度保守拒答，澄清提示后可确认部分应直接回答后，该轮评测回复率为 18/18。

注：该 30 题集同时用于阈值与提示词调优（开发集口径）；应用到新领域或更大知识库时需另建评测集重新校准阈值。

### 运行方式

先用同一份本地 `.env` 配置 Key（配置方法见后文“多角色 Agent 协作”），再执行：

```powershell
python -m hullkg.cli "激光经纬仪有什么用途？" --answer
python -m hullkg.cli "火星土壤的pH值是多少？" --answer
```

如果要复现上面的 30 题端到端指标：

```powershell
python scripts\evaluate_rag_answer.py
```

不加 `--answer` 时仍可离线只查看证据。四道低于阈值的可答题会明确显示“证据不足，不调用模型”；模型回答与证据编号会一并输出。

## 教材原文复核

原隔离记录并非直接丢弃：保留原始 76 条，对照《中级船体装配工工艺学》（金仲达编著，哈尔滨工程大学出版社，2007 年第 1 版）第六章“船体总装配”（印刷页 143–171）逐条核查。该 PDF 为 192 页扫描件，无文字层；先渲染并 OCR 定位章节，再人工阅读扫描页核对原句。仓库只保存短引文、页码与结构化结论，不附教材全文或扫描页。

复核后的 76 条状态：

- **46 条原样保留**；
- **23 条按教材修正后纳入**（含此前已修正的 `T0001`、16 条原隔离记录，以及复核中发现的 6 条原保留项错误）；
- **7 条继续隔离**，不进入默认检索。

典型修正：

- **OCR/术语**：`煤接电源设备→焊接电源设备`、`脑部立体分段→艉部立体分段`、`艇部下段定位→艉部下段定位`、`水平标杆→高度标杆`；`艄段合拢`按教材改为`艏总段合拢`。
- **关系类型**：四种建造方式与分段之间是使用/选取关系，不是 `composes`；`船台拉桩 composes 预埋槽钢→connects_to`；`船台合拢 performs 精度要求→requires`；`上甲板合拢 connects_to 松紧螺丝调整→uses`。
- **主客方向**：`临时支撑 uses 分总段`按原句改为`分总段 uses 临时支撑`；`分段划分图 uses 深化分段划分图`改为`深化分段划分图 uses 分段划分图`。
- **原保留项也有错误**：复核新发现并修正了 6 条，例如`船台拉桩`的关系、`水平标杆`的名称，以及`上甲板合拢`和`精度要求`的关系。

仍隔离的 7 条是 `T0049、T0052、T0054、T0057、T0059、T0067、T0075`。教材只支持部分相邻事实，或原断言把不同段落拼在一起。例如 `T0075` 的“50～100mm”是艉部下段第一次定位后与相邻分段的间距，不是“分段余量画线切割”的所在位置；`T0067` 的名称可确认为“艏艉段”，但原文没有 `composes 船台合拢` 的关系。逐条页码、短引文、修正前后值见 [review_sheet.csv](data/curation/review_sheet.csv) 和 [cleaning_report.json](data/curation/cleaning_report.json)。

## 快速体验：本地语义检索与 AI 回答演示

需要 Python 3.10+，无需 GPU 或 Neo4j。仅查看证据不需要大模型；点击“AI 回答”才需要华为云 MaaS Key 和网络。向量模型约 183 MB，不随仓库分发；下载到项目 `models` 目录即可，该目录已被 `.gitignore` 忽略。

```powershell
# 本地向量检索 + Web 演示只需最小依赖（不包含昇腾 notebook 专用固定版本包）
pip install -r requirements-vector.txt
# 如需复现华为昇腾 notebook 抽取实验，再额外执行：pip install -r requirements-optional.txt

modelscope download --model BAAI/bge-small-zh-v1.5 --local_dir models\bge-small-zh-v1.5
```

```powershell
python demo\demo_server.py
```

打开 <http://127.0.0.1:18200>：

- 力导向图展示复核版 91 个实体节点和 69 条关系边；
- 默认使用本地向量检索，显示相似度、命中实体与三元组证据；证据不足时明确提示；
- 配置 `.env` 后，“AI 回答”会基于已召回证据调用 `openPangu-2.1-Pro`，显示回答、引用编号、模型和耗时；
- 图上同步高亮相关实体和关系，便于讲解检索路径；
- 预设问题包括「激光经纬仪有什么用途？」「船台上的墩木有什么作用？」等。

如向量模型或索引不可用，证据检索会自动回退到原关键词模式；如未配置 MaaS Key，“AI 回答”按钮会禁用，纯证据检索仍可使用。

![原始抽取图谱局部，未做术语清洗](docs/original_graph.png)

上图为原始输出，保留了 OCR 错字（如「煤接电源设备」）和关系方向噪声，可用于后续错误分析。

也可以在命令行查看证据：

```powershell
python -m hullkg.cli "激光经纬仪有什么用途？"
python -m hullkg.cli "激光经纬仪有什么用途？" --answer
python -m hullkg.cli "火星土壤的pH值是多少？" --answer
python -m hullkg.cli "激光经纬仪有什么用途？" --retriever keyword --top-k 3
python -m hullkg.cli --stats
```

命令行默认 `--retriever auto`：优先使用本地向量，模型或索引不可用时回退关键词；`--retriever vector` 强制向量，`--retriever keyword` 强制原方案。`--min-score` 可调整拒答阈值，`--top-k` 控制证据条数。不加 `--answer` 只返回证据；加 `--answer` 时，检索通过后调用 MaaS 生成带引用回答，低于阈值则不调用模型。

## 测试与验证

```powershell
python -m unittest discover -s tests -v
```

当前 55 项测试通过，覆盖原始数据、检索、prompt、Notebook 输出保护、向量相似度排序、阈值放行与拒答、教材复核版的稳定 ID、审核表计数、文件哈希和原句证据完整性，以及 Agent 消息协议、校验回传、重试上限、合并去重、部分通过重试时的增量合并去重、Query 证据约束、置信度/关系类型边界、密钥脱敏、MaaS 请求构造和生成回答的引用/拒答分类。检索指标由 `scripts/evaluate_retrieval.py` 在 30 题评测集上复现（`data/retrieval_eval_results.json`），端到端回答指标由 `scripts/evaluate_rag_answer.py` 复现（`data/rag_answer_eval_results.json`）。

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

## 多角色 Agent 协作（openPangu-2.1-Pro API）

原始 Notebook 的四个角色共享一个模型实例并按固定顺序运行。新增的 Agent 工作流保留同一模型服务，但把角色拆成独立对象，并增加状态、消息和失败回传循环：

```mermaid
flowchart LR
    T[教材文本块] --> E[ExtractorAgent<br/>调用 MaaS 抽取]
    E -->|候选三元组| V[ValidatorAgent<br/>规则校验工具]
    V -->|校验问题 + 原候选| E
    V -->|通过批次| M[MergerAgent<br/>实体归一与去重]
    M -->|合并结果| Q[QueryAgent<br/>检索证据并生成回答]
```

- **独立状态**：每个 Agent 都有自己的 `inbox`、`outbox`、LLM 调用计数和阶段元数据；消息包含发送者、接收者、类型与载荷。
- **反馈回环**：Validator 会检查 JSON 解析、实体非空、关系白名单、自反、置信度等；不通过就把问题退回 Extractor，最多重试 2 次，仍不通过则记录为未解决。
- **工具与模型分工**：Extractor 和 Query 调用 `openPangu-2.1-Pro`；Validator 和 Merger 使用确定性规则工具，便于复现与审计。
- **Query 证据门槛**：Agent 路径处理新抽取的三元组，没有预构建的 BGE 索引，采用比原关键词回退更严格的词面检索：必须命中完整实体，或至少两个字符单元重叠；无证据则直接拒答。默认知识库的 BGE 向量检索仍独立保留。
- **协作日志**：逐条写入 `message`、`message_delivered`、`llm_call`、`validation`、`retry_scheduled`、`retry_exhausted`、`merge_completed` 等事件。
- **安全配置**：API Key 只从环境变量 `MAAS_API_KEY` 或本地 `.env` 读取；`.env` 已被 `.gitignore` 忽略，错误信息和日志不会输出 Key。

华为云 MaaS 的 `openPangu-2.1-Pro` 预置服务目前仅支持“西南-贵阳一”区域；需要先实名认证、配置 MaaS 委托授权并开通预置服务。

配置并运行：

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入华为云 MaaS API Key
python scripts\run_multi_agent.py --check-config
python scripts\run_multi_agent.py --input "path\to\source_text.txt" --question "激光经纬仪有什么用途？"
```

也可以只抽取、不提问：

```powershell
python scripts\run_multi_agent.py --input "path\to\source_text.txt" --max-retries 2
```

重试与合并的一致性设计：当同一文本块只有部分三元组通过校验时，已通过项先进入 Merger 队列，问题项退回 Extractor 重做；重试提示模型输出完整 JSON 数组，调度层会按规范化三元组键过滤本块已提交过的项，只把新增通过项发给 Merger，避免重复计数或模型改写旧条目造成重复边（对应单元测试 `test_partial_retry_does_not_double_commit_accepted_triples`）。

默认把结果写到 `docs/_local/agent_result.json`，把协作日志写到 `docs/_local/agent_traces/<run_id>.jsonl`；两者都被 Git 忽略。可用 `--output`、`--trace` 改写路径。模型配置项见 [.env.example](.env.example)，默认 `MAAS_MODEL=openpangu-2.1-pro`，并默认关闭深度思考以控制抽取任务的耗时和费用。

整章真实运行（2026-12-30，`openpangu-2.1-pro`）：将第六章 OCR 初稿按十节切分并对照原书扫描页校订后送入 Agent，共 **10 次 Extractor + 1 次 Query** 调用；Extractor 返回 **403 条候选**，Validator 规则校验全部通过，Merger 去重后 **402 条**；该轮未触发重试、无未解决文本块，共消耗 **34,467 tokens**。整章日志见[整章真实运行协作日志](docs/agent_trace_full_chapter.jsonl)；4 段短摘录用例见[快速验证日志](docs/agent_trace_example.jsonl)。

整章 402 条是未经人工复核的候选池，不应直接当作正式图谱或准确率指标；正式问答仍使用经过教材核对的 69 条。重试路径由测试桩和单元测试覆盖，真实整章样例未触发重试。当前仓库的 55 项测试覆盖 Agent 协议、重试、去重、证据约束、生成回答的引用与拒答、密钥脱敏和 API 请求构造；测试桩结果不冒充模型效果。

## 当前范围与后续

- **数据质量**：原始 76 条结果已逐条对照教材第六章扫描原文审核（46 条保留、23 条修正、7 条隔离），每条结论均附印刷页码和短引文，形成 69 条默认检索数据。当前数据定位为个人维护的可追溯知识库，正式工程应用建议由工艺专家再做一轮终审。
- **设计说明**：69 条复核数据用于正式问答；76 条早期抽取结果保留原始 OCR 与关系样本，用于错误分析与检索对比实验。
- **抽取范围**：原始实验仅覆盖第六章，本体尚未包含材料牌号、焊接电流等细粒度参数。早期方案采用单模型顺序提示；当前 `agents.py` 的四角色 Agent 共享同一个 openPangu 模型实例，通过独立 inbox/outbox、消息类型契约与失败回传协作，其中校验与合并由确定性规则完成，决策可复现且不额外消耗模型 Token。
- **Schema**：原始提示词列出 10 类关系，实际落盘使用 6 类标签，其中 `performs`、`located_at` 不在原提示清单内；清理版代码已显式记录这一差异。新增 Agent 抽取只提示实际的 6 类关系，并由 Validator 强制校验。
- **检索能力**：已实现本地向量主检索、阈值拒答、关键词回退，以及检索通过后的 `openPangu-2.1-Pro` 带引用回答；无答案题不调用模型。当前为单跳三元组召回，尚未实现多跳推理。
- **下一步**：对整章 Agent 候选池按与 69 条复核版相同的标准逐条审核；扩充独立评测集并重新校准阈值；继续改善“船尾/艉部”等同义问法和多证据排序。

## 仓库结构

```text
hull-process-knowledge-graph-rag/
├─ data/
│  ├─ kg_triples_multi_agent.json    # 原始 76 条抽取结果，未改
│  ├─ import_chapter6.cypher         # Neo4j 导入脚本
│  ├─ retrieval_eval.json            # 30题检索评测集与人工标准证据
│  ├─ retrieval_eval_results.json    # 三种检索方案的逐题结果
│  ├─ rag_answer_eval_results.json   # BGE+openPangu端到端回答逐题结果
│  ├─ kg_triples_reviewed.json       # 教材复核版69条（默认检索数据）
│  ├─ curation/review_sheet.csv      # 76条逐条结论、页码与原句证据
│  ├─ curation/cleaning_report.json  # 数量、哈希、修正与隔离记录
│  └─ vector_index/                  # 69×512 向量、文本映射、manifest
├─ hullkg/
│  ├─ data.py                        # 数据加载、统计
│  ├─ retrieval.py                   # 原关键词实体/证据检索
│  ├─ vector_retrieval.py            # 本地BGE向量检索、阈值拒答、回退入口
│  ├─ prompting.py                   # 证据格式、有约束 prompt
│  ├─ pipeline.py                    # 抽取流水线纯 Python 部分
│  ├─ llm.py                         # 华为云 MaaS OpenAI兼容客户端
│  ├─ agents.py                      # 四角色Agent、消息、反馈重试、协作日志
│  ├─ rag_answer.py                  # BGE证据+openPangu带引用回答
│  └─ cli.py                         # 命令行检索
├─ demo/
│  ├─ demo_server.py                 # 标准库 HTTP 服务
│  └─ index.html                     # 图谱、证据与AI回答界面
├─ scripts/
│  ├─ build_vector_index.py          # 编码三元组、生成manifest
│  ├─ query_vector_index.py          # 单条查询诊断
│  ├─ evaluate_retrieval.py          # 关键词/向量/混合对照评测
│  ├─ evaluate_rag_answer.py         # BGE检索→生成→引用/拒答评测
│  └─ run_multi_agent.py             # 运行MaaS多角色Agent并保存trace
├─ notebooks/openpangu_extraction_and_rag.ipynb
├─ tests/
│  ├─ test_kg.py
│  ├─ test_vector_retrieval.py
│  ├─ test_curation.py
│  ├─ test_agents.py
│  └─ test_rag_answer.py
├─ models/                           # 本地BGE模型（被gitignore，不随仓库分发）
├─ docs/original_graph.png
├─ docs/demo.png
├─ docs/agent_trace_example.jsonl
├─ docs/agent_trace_full_chapter.jsonl
├─ requirements-optional.txt
├─ .env.example
└─ README.md
```

## 数据来源与使用边界

领域语料来自《中级船体装配工工艺学》第六章。仓库不附带教材全文或扫描页，仅保存用于研究演示的结构化抽取记录、审核结论和短句引文；原书权利归权利人。代码可用于学习、复核与改进，抽取结果尚不作为施工依据。

---

作者：周诗漫 · 2026
