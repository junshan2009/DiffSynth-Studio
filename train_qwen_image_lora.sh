#!/usr/bin/env bash
set -euo pipefail

# ============ 按实际情况修改 ============
PROJECT_DIR="/app/piliang/DiffSynth-Studio-main"
MODEL_ROOT="/app/piliang/models/qwenimage21"
DATA_ROOT="/app/piliang/data"
METADATA="${DATA_ROOT}/meta_shayue_cleaned.csv"
# =======================================

cd "${PROJECT_DIR}"
export DIFFSYNTH_SKIP_DOWNLOAD=True

# 自动定位 processor 目录：哪个候选里有 preprocessor_config.json 就用哪个
PROCESSOR_DIR=""
for cand in "${MODEL_ROOT}/processor" \
            "/app/piliang/models/Qwen/Qwen-Image-2.1/processor" \
            "/piliang/models/Qwen/Qwen-Image-2.1/processor"; do
  if [ -f "${cand}/preprocessor_config.json" ]; then PROCESSOR_DIR="${cand}"; break; fi
done
[ -n "${PROCESSOR_DIR}" ] || { echo "[FATAL] 找不到含 preprocessor_config.json 的 processor 目录"; exit 1; }
echo "[OK] processor: ${PROCESSOR_DIR}"

# 预检
[ -f "${METADATA}" ] || { echo "[FATAL] 缺标注文件 ${METADATA}"; exit 1; }
for f in model_index.json transformer text_encoder vae; do
  [ -e "${MODEL_ROOT}/${f}" ] || { echo "[FATAL] 缺 ${MODEL_ROOT}/${f}"; exit 1; }
done
python3 - <<'PY'
import pandas as pd, sys
df = pd.read_csv("/app/piliang/data/meta_shayue_cleaned.csv")
miss = [c for c in ("image", "prompt") if c not in df.columns]
if miss:
    sys.exit(f"[FATAL] CSV 缺列 {miss}，实际列: {list(df.columns)}")
print(f"[OK] CSV {len(df)} 行, 列: {list(df.columns)}")
PY

CMD=(
  accelerate launch examples/qwen_image_21/model_training/train.py
  --dataset_base_path "${DATA_ROOT}"
  --dataset_metadata_path "${METADATA}"
  --max_pixels 1548576
  --dataset_repeat 3
  --model_id_with_origin_paths "${MODEL_ROOT}:transformer/diffusion_pytorch_model*.safetensors,${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:vae/diffusion_pytorch_model*.safetensors"
  --processor_path "${PROCESSOR_DIR}"
  --learning_rate 1e-4
  --num_epochs 10
  --remove_prefix_in_ckpt "pipe.dit."
  --output_path "${PROJECT_DIR}/models/shayue_qi21"
  --lora_base_model dit
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj"
  --lora_rank 32
  --find_unused_parameters
  --use_gradient_checkpointing
)
echo "[RUN] ${CMD[*]}"
"${CMD[@]}"
