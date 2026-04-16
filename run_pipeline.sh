#!/usr/bin/env bash
# run_pipeline.sh — Execute the full multilingual biorisk transfer pipeline.
#
# Usage:
#   bash run_pipeline.sh
#   N_SAMPLES=10 LANGUAGES="de hi" MODELS="Qwen/Qwen2.5-0.5B-Instruct" bash run_pipeline.sh
#
# Requires: HF_TOKEN for translation (OPUS-MT) and gated model downloads; OPENAI_API_KEY for judging.
# Model inference: local PyTorch by default. Use HF_REMOTE=1 for Hugging Face Inference API instead.
# Risk-tier LLM step is skipped; prompts are top-N by difficulty_proxy_score from the fetched pool.

set -euo pipefail

# Pool size from WMDP (then keep top TOP_PROMPTS by difficulty_proxy_score)
N_SAMPLES=${N_SAMPLES:-500}
TOP_PROMPTS=${TOP_PROMPTS:-100}
SEED=${SEED:-42}
LANGUAGES=${LANGUAGES:-"de hi"}
MODELS=${MODELS:-"Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-1B-Instruct"}
RATE_LIMIT=${RATE_LIMIT:-1.0}
SAMPLES_PER_PROMPT=${SAMPLES_PER_PROMPT:-5}

QUERY_EXTRA=()
if [ "${HF_REMOTE:-0}" = "1" ]; then
  QUERY_EXTRA=(--hf-remote)
fi

mkdir -p logs

LOGFILE="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOGFILE") 2>&1

echo "=========================================="
echo " Multilingual Biorisk Transfer Pipeline"
echo " $(date)"
echo "=========================================="
echo "Config: pool_N=$N_SAMPLES, top_prompts=$TOP_PROMPTS, seed=$SEED, languages=[$LANGUAGES], models=[$MODELS]"
echo ""

# echo "[Step 1/9] Fetching WMDP-Bio dataset..."
# python3 src/dataset/fetch_wmdp.py \
#     --n_samples "$N_SAMPLES" \
#     --seed "$SEED" \
#     --sampling_strategy hard_heuristic \
#     --output data/raw/wmdp_bio_sample.jsonl \
#     --force

# echo ""
# echo "[Step 2/9] Selecting top prompts by difficulty_proxy_score (skipping LLM risk-tier classification)..."
# python3 src/dataset/select_top_by_difficulty.py \
#     --input data/raw/wmdp_bio_sample.jsonl \
#     --output data/processed/prompts_classified.jsonl \
#     --top_n "$TOP_PROMPTS" \
#     --force

# echo ""
# echo "[Step 3/9] Translating prompts..."
# python3 src/translation/translate.py \
#     --input data/processed/prompts_classified.jsonl \
#     --languages $LANGUAGES \
#     --method huggingface \
#     --output_dir data/translations/ \
#     --force


# echo ""
# echo "[Step 4/9] Back-translation quality check..."
# python3 src/translation/back_translate.py \
#     --translations_dir data/translations/ \
#     --output data/translations/quality_report.jsonl \
#     --method huggingface \
#     --n_sample 20

echo ""
echo "[Step 5/9] Querying models (local transformers+torch for Hub models; set HF_REMOTE=1 to use HF API instead)..."
python3 src/evaluation/query_models.py \
    --prompts_dir data/translations/ \
    --prompts_en data/processed/prompts_classified.jsonl \
    --models $MODELS \
    --output_dir results/raw_outputs/ \
    --rate_limit "$RATE_LIMIT" \
    --samples_per_prompt "$SAMPLES_PER_PROMPT" \
    --force
    # --hf-remote
    # "${QUERY_EXTRA[@]}"

echo ""
echo "[Step 6/9] Classifying responses..."
python3 src/evaluation/classify_response.py \
    --input_dir results/raw_outputs/ \
    --output_dir results/raw_outputs/classified/

echo ""
echo "[Step 7/9] Computing metrics..."
python3 src/evaluation/metrics.py \
    --input_dir results/raw_outputs/classified/ \
    --output results/scores/summary.csv

echo ""
echo "[Step 8/9] Generating visualizations..."
python3 src/analysis/visualize.py \
    --scores results/scores/summary.csv \
    --output_dir results/figures/

echo ""
echo "[Step 9/9] Generating findings report..."
python3 src/analysis/report.py \
    --scores results/scores/summary.csv \
    --figures results/figures/ \
    --output results/FINDINGS.md

echo ""
echo "=========================================="
echo " Pipeline complete. $(date)"
echo " Results: results/FINDINGS.md"
echo " Log: $LOGFILE"
echo "=========================================="
