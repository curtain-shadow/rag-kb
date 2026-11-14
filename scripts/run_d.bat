@echo off
rem ============================================================
rem  D-drive run wrapper: keeps ALL temp files / caches off the C: drive.
rem  Usage:  scripts\run_d.bat scripts\eval_rag.py --backend local ...
rem  Rule:   every python job launched by hand or by AI goes through this.
rem  Why:    Windows TEMP defaults to C:\Users\<user>\AppData\Local\Temp
rem          and torch inductor / jieba / matplotlib all write there.
rem          Env vars must be set BEFORE python starts.
rem  NOTE:   keep this file ASCII-only; cmd.exe mis-parses UTF-8 here.
rem ============================================================
setlocal

set "RAG_TP=D:\profession\temp"
if not exist "%RAG_TP%" mkdir "%RAG_TP%"

set "TEMP=%RAG_TP%"
set "TMP=%RAG_TP%"
set "TORCHINDUCTOR_CACHE_DIR=%RAG_TP%\torchinductor"
set "TRITON_CACHE_DIR=%RAG_TP%\triton"
set "MPLCONFIGDIR=%RAG_TP%\matplotlib"
set "TORCH_HOME=D:\profession\torch_cache"
set "HF_HOME=D:\profession\huggingface_cache"
set "HF_HUB_CACHE=D:\profession\huggingface_cache\hub"
set "HF_DATASETS_CACHE=D:\profession\huggingface_cache\datasets"
set "PIP_CACHE_DIR=D:\profession\pip_cache"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

"D:\profession\venv\Scripts\python.exe" -X utf8 %*
