@echo off
rem ============================================================
rem  DPO v3 full validation chain: in-domain 200 -> OOD 50
rem  Sequential because both share the same 8GB GPU.
rem  Refuses to run if target result files exist (P31: stale cache).
rem  Keep this file ASCII-only; cmd.exe mis-parses UTF-8 here.
rem ============================================================
setlocal
set "RAG=D:\profession\rag_kb"
set "PY=%RAG%\scripts\run_d.bat"
set "MD=D:\profession\models\Qwen2.5-1.5B-Instruct"
set "ADP=%RAG%\data\lora_qwen_rag_dpo_v3"

if exist "%RAG%\data\eval_results_dpo_v3.json" (
  echo REFUSE: %RAG%\data\eval_results_dpo_v3.json exists. Delete it first.
  exit /b 2
)
if exist "%RAG%\data\eval_results_ood_dpo_v3.json" (
  echo REFUSE: %RAG%\data\eval_results_ood_dpo_v3.json exists. Delete it first.
  exit /b 2
)

echo [1/2] in-domain 200 - %TIME%
call "%PY%" "%RAG%\scripts\eval_rag.py" --backend local --model "%MD%" --adapter "%ADP%" --out "%RAG%\data\eval_results_dpo_v3.json" --report "%RAG%\data\eval_report_dpo_v3.txt"
echo indomain exit=%ERRORLEVEL%

echo [2/2] OOD 50 - %TIME%
call "%PY%" "%RAG%\scripts\eval_rag.py" --backend local --model "%MD%" --adapter "%ADP%" --eval-set "%RAG%\data\eval_ood_set.json" --out "%RAG%\data\eval_results_ood_dpo_v3.json" --report "%RAG%\data\eval_report_ood_dpo_v3.txt"
echo ood exit=%ERRORLEVEL%

echo ALL DONE - %TIME%
