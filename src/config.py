# -*- coding: utf-8 -*-
"""全局配置：从 .env 加载，统一管理 API Key / 路径 / 模型参数"""
import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# HuggingFace 兜底配置：国内直连 huggingface.co 超时，必须走镜像；缓存放 D 盘。
# 用 setdefault 只在 shell 未设置时补上，不影响用户已配置的环境变量。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(ROOT.parent / "huggingface_cache"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT.parent / "huggingface_cache" / "hub"))

# 临时目录自检（ISSUES P32）：torch inductor 编译缓存、jieba 词典缓存、matplotlib 字体缓存
# 都写在 TEMP 下，而 Windows 默认 TEMP 在 C 盘。缓存路径在进程启动时即定死，事后无法迁移，
# 所以在这里喊出来——不然只会表现为"C 盘莫名其妙变满"。
# 想要真正拦住（而不只是警告），启动时设置 RAG_STRICT_TEMP=1。
_TEMP_DIR = os.environ.get("TEMP") or os.environ.get("TMP") or ""
if _TEMP_DIR.upper().startswith("C:"):
    _msg = (
        f"[临时目录告警] TEMP 仍指向 C 盘：{_TEMP_DIR}\n"
        f"  本次运行产生的缓存会占用 C 盘空间。请改用 scripts\\run_d.bat 启动，"
        f"或确认用户级 TEMP 已改为 D:\\profession\\temp（改完需重启终端/VSCode 才生效）。"
    )
    if os.environ.get("RAG_STRICT_TEMP") == "1":
        raise RuntimeError(_msg)
    import warnings as _warnings

    _warnings.warn(_msg, stacklevel=1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM（DeepSeek 主，GLM 降级）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # LLM 后端（deepseek | local | local-http）；local 用本地 transformers 模型（LoRA 可选），
    # local-http 指向 Ollama / llama.cpp 的 OpenAI 兼容端点（GGUF 部署，进程隔离不占本进程显存）
    llm_backend: str = "deepseek"
    local_model_path: str = r"D:\profession\models\Qwen2.5-1.5B-Instruct"
    local_adapter_path: str = ""  # 空 = 只用基座；加载 LoRA 用 eval_rag.py --adapter 或 LocalModelClient(adapter_path=...) 显式传入
    local_http_base_url: str = "http://127.0.0.1:8080/v1"
    local_http_model: str = "qwen2.5-1.5b-instruct"

    # 路径
    data_dir: Path = ROOT / "data"
    docs_dir: Path = ROOT / "data" / "docs"

    # 检索参数（父子分块 / 融合）
    child_chunk_size: int = 512
    parent_chunk_size: int = 1536
    top_k_dense: int = 20
    top_k_sparse: int = 20
    top_k_final: int = 6


settings = Settings()
