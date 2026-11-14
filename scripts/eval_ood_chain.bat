@echo off
rem ============================================================
rem  OOD (out-of-domain) evaluation chain: base -> SFT -> DPO
rem  Runs sequentially because all three share one 8GB GPU.
rem  Usage:  scripts\eval_ood_chain.bat
rem  Keep this file ASCII-only; cmd.exe mis-parses UTF-8 here.
rem ============================================================
setlocal
set "RAG=D:\profession\rag_kb"
set "PY=%RAG%\scripts\run_d.bat"
set "ES=%RAG%\data\eval_ood_set.json"
set "MD=D:\profession\models\Qwen2.5-1.5B-Instruct"

echo [1/3] base - %TIME%
call "%PY%" "%RAG%\scripts\eval_rag.py" --backend local --model "%MD%" --eval-set "%ES%" --out "%RAG%\data\eval_results_ood_base.json" --report "%RAG%\data\eval_report_ood_base.txt"
echo base exit=%ERRORLEVEL%

echo [2/3] SFT - %TIME%
call "%PY%" "%RAG%\scripts\eval_rag.py" --backend local --model "%MD%" --adapter "%RAG%\data\lora_qwen_rag" --eval-set "%ES%" --out "%RAG%\data\eval_results_ood_sft.json" --report "%RAG%\data\eval_report_ood_sft.txt"
echo sft exit=%ERRORLEVEL%

echo [3/3] DPO - %TIME%
call "%PY%" "%RAG%\scripts\eval_rag.py" --backend local --model "%MD%" --adapter "%RAG%\data\lora_qwen_rag_dpo" --eval-set "%ES%" --out "%RAG%\data\eval_results_ood_dpo.json" --report "%RAG%\data\eval_report_ood_dpo.txt"
echo dpo exit=%ERRORLEVEL%

echo ALL DONE - %TIME%
