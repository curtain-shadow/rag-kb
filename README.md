# 深度 RAG 知识库问答系统

一个从零实现、对标工业级的检索增强生成（RAG）项目：多格式文档解析 → 父子分块 → 混合检索（稠密 + 稀疏 + RRF 融合）→ Cross-Encoder 重排 → LLM 带引用生成 → FastAPI + SSE 流式服务 + 全链路可观测。

适合作为 AI 应用 / RAG / Agent 岗位的面试作品：**每一层都不是套库，能讲清楚「为什么这么设计」**。

---

## 架构

```
                          ┌────────────────────────────────────────────┐
  多格式文档 ──解析──▶     │  PDF / DOCX / TXT / Markdown               │
  (PyMuPDF·python-docx)   └──────────────────┬─────────────────────────┘
                                             ▼
                          父子分块（子块 512 / 父块 1536，parent_chunk_id 关联）
                                             │
                    ┌────────────────────────┼─────────────────────────┐
                    ▼                        ▼                          │
            稠密检索 BGE-M3            稀疏检索 BM25 + jieba         （离线建索引）
            （dense head · FAISS/Milvus）（自实现倒排索引）
                    └────────────┬───────────┘
                                 ▼
                          RRF 倒数排名融合（k=60）
                                 ▼
                          父块去重（多子块 → 同一父块）
                                 ▼
                      Cross-Encoder 重排（bge-reranker-v2-m3）
                                 ▼
                      LLM 带引用生成（DeepSeek / GLM 降级）
                                 ▼
                    FastAPI + SSE 流式 + trace 可观测
```

## 检索流程（核心）

1. **解析**：`src/parsing/` 注册式多解析器，按扩展名路由到 PDF / DOCX / TXT 解析器，统一产出 `ParsedDocument`。
2. **分块**：`ParentChildChunker` 把文档切成短**子块**（512 字，用于检索）与长**父块**（1536 字，用于喂 LLM），用 `parent_chunk_id` 关联。
3. **混合召回**：`HybridRetriever` 并行跑两条路——稠密（BGE-M3 语义向量 + FAISS 余弦）与稀疏（自实现 BM25 + jieba 分词），各取 top-20，用 **RRF** 融合。
4. **父块去重**：命中的多个子块可能属于同一父块，按 `parent_chunk_id` 去重，避免重复上下文。
5. **重排**：`CrossEncoderReranker` 对去重后的父块精排，取 top-4。
6. **生成**：`RAGPipeline` 把父块拼成 `[i] 段落` 参考资料注入 prompt，要求 LLM 句末标注 `[1][2]` 引用，且**资料不足时明确说明、不编造**。

## 技术栈

| 层 | 选型 |
|---|---|
| 语言 / 推理 | Python 3.13 · PyTorch 2.13.0+cu126（RTX 4060 Laptop 8GB） |
| 稠密向量 | `BAAI/bge-m3`（只加载 dense head）· faiss-cpu（`IndexFlatIP` 归一化=余弦）／ Milvus（HNSW ANN + COSINE，可切换） |
| 稀疏检索 | 自实现 BM25（k1=1.5, b=0.75）+ jieba 分词 |
| 融合 / 重排 | RRF（k=60）· `BAAI/bge-reranker-v2-m3` Cross-Encoder |
| LLM | DeepSeek（`deepseek-chat`）主，GLM 降级；本地 Qwen2.5-1.5B-Instruct（transformers / + LoRA / GGUF 三态可切换） |
| 服务 | FastAPI · uvicorn · sse-starlette（SSE 流式） |

## 四个「为什么」（面试追问必答）

1. **为什么向量 + BM25 双路，而不只用向量？**
   稠密向量擅长语义泛化（同义词、改写），但对**专有名词 / 精确关键词 / 低频术语**不敏感；BM25 靠词频倒排精确匹配这些词。两者召回有互补性，混合后召回率更稳。
2. **为什么 RRF，而不是对分数加权求和？**
   稠密相似度（内积/余弦）与 BM25 分数**尺度完全不一致**，无法直接加权；RRF 只看各路的**排名**（`1/(k+rank)`）而非绝对分，天然跨模型可比、无需归一化，且对单路异常分数鲁棒。
3. **为什么「子块检索 + 父块上下文」，而不是直接用长块检索？**
   向量 embedding 对**长文本会稀释语义**（一句话埋进一大段里就检索不到）；短子块语义聚焦、召回更准。但短块信息量不足，于是命中子块后映射回其**父块**，把完整上下文喂给 LLM，兼顾「检得准」与「答得全」。
4. **为什么 Cross-Encoder 只重排 top-k，不能全库重排？**
   Cross-Encoder 把 query 与候选**拼接后一起进编码器**，是逐对 O(N) 推理，无法像双塔那样预编码后做 ANN 检索，全库 N 太大根本跑不动。所以它是「精排」，只对粗召回后的 top-k 候选做精排，双塔粗排 + Cross-Encoder 精排是工业标准组合。

## 量化评估（检索消融 + 端到端 LLM-as-judge）

评测集在中文维基语料（当前 **6932 子块 / 1822 父块**）上自建，**每条 query 都带「参考答案 + gold 父块」**（语义级标注、非关键词反查，避免偏向 BM25）。两套脚本共用同一套 gold。

### 端到端三指标（`scripts/eval_rag.py`，200 条 × 3 次运行，DeepSeek 当裁判，自实现 judge 不依赖 ragas）

| 指标 | 分数 | 口径 |
|---|---|---|
| **忠实度 Faithfulness** | **99.8% ± 0.3%** | 有依据陈述 / 总陈述（拆句逐条判定） |
| **答案相关性 Answer Relevance** | **4.94 ± 0.01 / 5** | 对照参考答案 1–5 分 |
| **引用准确率 Citation Precision** | **98.1% ± 0.4%** | 准确引用 / 总引用 = 795/810 |
| **引用覆盖率 Citation Coverage** | **99.8% ± 0.3%** | 含引用答案 / 总答案 |

> 注：200 条中 3 条（q021/q176/q185）gold 父块含政治历史内容、被 DeepSeek 审核拦截（Content Exists Risk），跳过不计入指标，有效 197 条。分数为 3 次运行（seed=42/43/44）的均值 ± 标准差。

检索侧（同一 200 条，full 配置，Cross-Encoder 重排 top-4，检索确定性方差 0）：**Hit@1 93.9% / Hit@3 99.5% / Hit@4 99.5%**。

### 检索消融（`scripts/eval_ablation.py`，200 条，中文维基语料）

| 配置 | Hit@1 | Hit@3 | Hit@4 |
|---|---|---|---|
| **full（BM25 + 稠密 + RRF + 重排）** | **94.0%** | **99.5%** | **99.5%** |
| no-rerank（BM25 + 稠密 + RRF） | 80.0% | 92.5% | 95.5% |
| dense-only（仅稠密向量） | 84.5% | 94.0% | 95.0% |

两条结论（诚实口径）：

1. **重排是精度主力，且大语料上更显著**：Cross-Encoder 精排把 Hit@1 从 80.0% 提到 94.0%（**+14pp**，小语料时仅 +5pp），Hit@3 92.5%→99.5%——「双塔粗排 + Cross-Encoder 精排」的工业组合在大语料上价值更大。
2. **BM25 单独是负贡献，配合重排才为正**：无重排阶段，加 BM25 反而把 Hit@1 从 84.5% 拉到 80.0%（-4.5pp，BM25 的精确词匹配把语义相关但非 gold 的父块顶进 top-1）；但 full（BM25+重排）最终 94.0% 最优——BM25 的价值是「多召回候选、交给重排筛选」，直接当最终排序反而有害。

复现：

```bash
python scripts/eval_ablation.py   # 检索消融 + Hit Rate（加载 BGE-M3 + reranker，约 1–2 分钟）
python scripts/eval_rag.py --runs 3 --seed 42   # 端到端 LLM-as-judge 三指标 + Hit Rate（200 条 × 3 runs，可断点续跑）
```

## 公开基准对齐（C-MTEB + BEIR，`scripts/eval_mteb.py`）

用项目**同一款 BGE-M3 dense 头**（与 `src/retrieval/dense.py` 完全一致），跑 mteb 标准检索任务，给「检索做没做对」一个外部参照，而非自建评测集的自说自话。

| 任务 | 语种 | NDCG@10 | Recall@100 |
|---|---|---|---|
| T2Retrieval | 中文 | **0.811** | 0.931 |
| MMarcoRetrievalMultilingual | 多语（8 子集） | 0.720–0.818（zh **0.773**） | — |
| CmedqaRetrieval | 中文医疗 | 0.338 | 0.714 |
| NFCorpus | 英文（对照） | 0.316 | 0.284 |
| SciFact | 英文（对照） | 0.644 | 0.904 |
| DuRetrieval | 中文（百度知道） | **0.840** | 0.967 |

三条诚实口径：

1. **中文主力站得住**：T2Retrieval 0.811、MMarco 中文子集 0.773，与 BGE-M3 官方 C-MTEB 一个量级，证明 dense 头 + L2 归一化 + 内积索引的实现正确。
2. **英文两行仅作对照**：BGE-M3 是中文模型，NFCorpus / SciFact 分数不参与结论，只证明「检索栈可复用、能对齐英文基准」。
3. **Cmedqa 偏低有工程原因**：医疗文档长，fp16 + `max_seq_length=512`（8GB 卡 OOM 的取舍）截断尾部关键信息，且 mteb 该 task 用 dev split、比 C-MTEB 原版口径更硬——如实标注，不掩饰也不夸大。

复现：

```bash
python scripts/eval_mteb.py   # 全部 6 个任务（结果缓存 C:\Users\71894\.cache\mteb，按任务原子缓存、可断点续跑）
```

## 本地 LoRA 微调（`src/finetune/` + `scripts/train_lora.py`）

用 DeepSeek 合成 **294 条「带引用 RAG 问答」SFT 数据**（每条 `[i]` 引用经校验真实存在于给定资料，不合格丢弃），对 **Qwen2.5-1.5B-Instruct** 做**纯 LoRA bf16 微调**——不量化、不依赖 bitsandbytes / trl，手写训练循环。

- **配置**：r=16 / alpha=32 / dropout=0.05，target=7 个注意力+FFN 投影层，可训练 **18.46M（1.18%）**；gradient checkpointing + 分块交叉熵（15.2w 词表 logits 分块算），8GB 卡峰值显存 **~5.2GB**。
- **训练**：3 epoch，265 train / 29 val，val_loss `0.3787 → 0.3582`，adapter 存 `data/lora_qwen_rag`。
- **权重不入库**：`data/lora_qwen_rag/` 已 gitignore，用 `scripts/train_lora.py` 一键复现。
- **关键坑（8GB 卡 OOM 根因）**：transformers 无 padding 时默认走原生 GQA SDPA 内核（`enable_gqa=True`），torch 2.13 上把 T×T 注意力分数物化出来、显存 O(T²) 直接 OOM；在 `src/finetune/train.py` monkeypatch `use_gqa_in_sdpa→False` 强制 `repeat_kv` 展开路径后，峰值 7.9GB→5.2GB。

### 四路生成后端对比（`scripts/eval_compare.py`，200 条评测集 n=197，裁判=DeepSeek）

检索 / 重排 / 评测集完全相同，只换生成后端（3 条敏感条目 q021/q176/q185 被 DeepSeek 审核拦截，四路一致跳过）：

| 指标 | DeepSeek(云端) | Qwen-1.5B 基座 | Qwen-1.5B + LoRA | Qwen-1.5B GGUF(fp16) |
|---|---|---|---|---|
| 忠实度 Faithfulness | 99.5% | 87.2% | 96.1% | 90.1% |
| 相关性 Relevance /5 | 4.95 | 4.40 | 4.52 | 4.43 |
| 引用准确率 Cit.Prec | 97.8% | — | 85.2% | — |
| 引用覆盖率 Cit.Cov | 100.0% | 0.5% | 84.8% | 0.5% |
| 检索 Hit@1 / 3 / 4 | 93.9 / 99.5 / 99.5% | 同 | 同 | 同 |

> 注：基座与 GGUF 两列引用覆盖率仅 0.5%（197 条各仅 1 条带引用），引用准确率无统计意义故标「—」。基座列此前因 `config.py` 里 `local_adapter_path` 默认值误指向 LoRA 目录、导致误加载 LoRA，已修复（默认值改空）并重跑修正。

四条诚实结论（n=197，比例指标 95% 置信区间约 ±7pp）：

1. **检索指标四者完全一致**（Hit@1 93.9%）—— 对比实验公平性成立（hit rate 只取决于检索/重排，与生成后端无关）。
2. **引用能力是 LoRA 微调独有的**：纯基座（bf16 与 GGUF fp16）几乎不带 `[i]` 引用（覆盖率 0.5%），LoRA 教会了带引用（0.5%→84.8%；旧 30 条测出的 100% 是样本小的高估，200 条更真实）。
3. **LoRA 微调还带来忠实度与相关性提升**：忠实度 87.2%→96.1%（+8.9pp，学会「只依据资料、资料不足不编造」）、相关性 4.40→4.52；引用准确率 85.2% 仍低于 DeepSeek 97.8%，小数据量对「引用标得准不准」提升有限。忠实度 DeepSeek 99.5% vs LoRA 96.1% 的 3.4pp 差距在 n=197 下尚未达统计显著，引用能力才是四路间最明确的区分度。
4. **GGUF fp16 部署不损质量**：忠实度 90.1% / 相关性 4.43，均不低于基座 bf16（87.2% / 4.40）——「转换/量化不丢精度」成立；但作为基座它同样不产引用，部署端要带引用需走「LoRA 合并 → 导出 GGUF」。

## 延伸思考：数据飞轮与自噬（面试加分）

「数据飞轮」的价值在于把上线后的失败样本变成下一轮训练信号（失败样本 → 引用校验筛选 → 偏好对 → 增量微调 → 固定评测集回归），但它的核心风险是**自噬**：拿模型自己的输出训模型，会分布收窄、幻觉固化——没有刹车的飞轮会空转甚至反转。本项目对飞轮的态度是「懂机制、不空转」：

1. **引用校验是确定性刹车**：`[i]` 是否落在实际检索到的 chunk 集合、编号是否越界，是纯代码可判定的硬过滤（`scripts/sample_for_manual_review.py` 里 `has_cit && acc==total` 即此逻辑）；而「引用是否真支撑该陈述」的 faithfulness 是 LLM-judge 的软判断——硬过滤做筛、软判断做排序，两者分工。
2. **固定评测集是回归锚点**：200 条语义级标注（gold 父块 + 参考答案）永不进训练数据，任何增量微调都在它上回归，防「越训越偏」。
3. **DPO 走 RLAIF 离线版（计划中）**：两个后端各生成一版 + judge 打分构造 chosen/rejected 偏好对；**偏好对的 query 独立生成、绝不取自 200 条评测集**，避免「用评测集训练又用评测集评测」的泄漏式自噬。

## 本地 GGUF 部署（`scripts/serve_local.bat`，llama.cpp）

用 llama.cpp 把 Qwen2.5-1.5B 部署为本地 OpenAI 兼容服务，一键启动：

```bat
scripts\serve_local.bat   # 起 http://127.0.0.1:8080/v1，fp16 GGUF，全层 offload GPU
```

- **选型**：llama.cpp（Windows 友好、一条命令起）；模型用 **Qwen2.5-1.5B-Instruct GGUF fp16**（先不量化，消除「量化掉精度」的疑虑）。
- **零改动接入**：llama-server 暴露 OpenAI 兼容端点，`LocalOpenAIClient` 复用 DeepSeek 协议封装，`llm_backend=local-http` 一键切换，业务代码不变。
- **实测**：70 tok/s（GPU 显存带宽受限），29/29 层全 offload GPU。
- **质量**：见上「四路对比」——忠实度 90.4% / 相关性 4.43，不损基座 bf16；但不产引用（基座天然行为）。部署端要带引用 → 走「LoRA 合并 → 导出 GGUF」（`llama-export-lora`）。

复现：

```bash
D:/profession/venv/Scripts/python.exe scripts/eval_rag.py --backend local-http --out data/eval_results_local_http.json
```

## 目录结构

```
rag_kb/
├── src/
│   ├── config.py              # pydantic-settings 读 .env；HF 镜像/缓存兜底
│   ├── llm.py                 # DeepSeek OpenAI 客户端，chat / chat_stream
│   ├── rag.py                 # RAGPipeline：召回→去重→重排→带引用生成（含 trace）
│   ├── api.py                 # FastAPI：/health /ask /ask/stream
│   ├── parsing/               # 多格式解析（注册式，get_parser 路由）
│   ├── chunking/              # ParentChildChunker 父子分块
│   ├── retrieval/             # sparse / dense / milvus_index / hybrid / reranker
│   └── finetune/              # LoRA 微调：data（合成数据加载）+ train（手写训练循环）
├── scripts/                   # Day1 + Week1-4 逐周验证脚本 + eval_ablation / eval_rag / eval_compare / train_lora / serve_local.bat
├── data/docs/                 # 待入库文档（PDF/DOCX/TXT/MD）
├── data/eval_set.json         # 端到端评测集（200 条：query / 参考答案 / gold 父块）
├── requirements.txt
├── PROCESS.md                 # 项目从 0 到 1 的完整实现过程（面试前通读）
└── .env                       # API Key（已 gitignore）
```

## 快速开始

```bash
# 1. 环境（已在 D 盘 venv，见下方「环境说明」）
D:/profession/venv/Scripts/python.exe -m pip install -r requirements.txt
# torch GPU 版单独装：
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. 配置 .env（项目根目录）
#   DEEPSEEK_API_KEY=sk-...
#   DEEPSEEK_BASE_URL=https://api.deepseek.com
#   DEEPSEEK_MODEL=deepseek-chat

# 3. 启动服务（默认入库 data/docs/wiki_zh_sample.md，中文维基语料）
HF_ENDPOINT=https://hf-mirror.com \
  D:/profession/venv/Scripts/python.exe -m uvicorn src.api:app --app-dir D:/profession/rag_kb --port 8000

# 4. 调用
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"query":"智能客服多智能体Agent用什么框架实现？"}'
curl -N -X POST http://127.0.0.1:8000/ask/stream -H "Content-Type: application/json" \
     -d '{"query":"深度RAG知识库项目用了哪些技术栈？"}'
```

### 接口

- `GET /health` → `{"status":"ok","ready":true}`（流水线是否已构建）
- `POST /ask` → 非流式 JSON：`{answer, sources[], trace{timing_ms}}`
- `POST /ask/stream` → SSE 流：`sources`（命中父块 + 检索耗时）→ 多个 `delta`（答案 token）→ `done`（全链路耗时）

### 逐周验证

```bash
python scripts/day1_verify_gpu.py      # GPU / CUDA
python scripts/day1_test_llm.py        # DeepSeek 连通
python scripts/day1_test_embedding.py  # BGE-M3 向量
python scripts/week1_test_parse_chunk.py  # 解析 + 分块
python scripts/week2_test_retrieval.py    # 混合检索 + RRF
python scripts/week3_test_rag.py          # 重排 + 带引用生成
python scripts/week4_test_stream.py       # 流式 + trace
python scripts/week4_test_api.py          # 服务端到端（需先起服务）
python scripts/week5_test_milvus.py       # Milvus 后端对比
python scripts/eval_ablation.py           # 检索消融 + Hit Rate@k
python scripts/eval_rag.py                # 端到端 LLM-as-judge 三指标 + Hit Rate
```

## 环境说明（D 盘 / 国内网络）

- 全部落在 D 盘，不占 C 盘：venv 在 `D:\profession\venv`，模型缓存在 `D:\profession\huggingface_cache`，pip 缓存在 `D:\profession\pip_cache`。
- 国内直连 `huggingface.co` 超时，`config.py` 里已 `setdefault("HF_ENDPOINT", "https://hf-mirror.com")` 兜底走镜像，无需每次手动 export。
- `.env` 含 API Key，已加入 `.gitignore`，**切勿提交**。

## Week5：Milvus 向量库（已完成）

稠密后端从 faiss-cpu 升级到 Milvus（Milvus Lite 本地模式，`pip install pymilvus[milvus_lite]`，免 Docker）：

- **为什么升级**：faiss.IndexFlatIP 是暴力全扫（每次查询 O(N)、索引只在内存、进程退出即丢）；Milvus 用 **HNSW 图索引做近似最近邻（ANN）**，亚线性查询可撑百万级语料，且**集合落盘 .db 持久化**、生产可分布式扩展。
- **可切换**：`MilvusIndex` 与 `DenseIndex` 同一鸭子类型接口，`HybridRetriever(chunks, dense=MilvusIndex())` 一键切后端；小语料下两后端 Top5 命中与余弦分数完全一致（ANN 无召回损失）。

接口与启动方式不变，见上文「快速开始」。验证脚本 `scripts/week5_test_milvus.py`。
