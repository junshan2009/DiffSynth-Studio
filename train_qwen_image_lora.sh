#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/app/piliang/DiffSynth-Studio-main"
MODEL_ROOT="/app/piliang/models/qwenimage21"
DATA_ROOT="/app/piliang/data"
METADATA="${DATA_ROOT}/meta_shayue_cleaned.csv"
PROCESSOR_DIR="${MODEL_ROOT}/processor"

cd "${PROJECT_DIR}"
export DIFFSYNTH_SKIP_DOWNLOAD=True

# ---- 预检：任何一项不满足立刻退出，不等 traceback ----
[ -f "${METADATA}" ] || { echo "[FATAL] 缺标注文件 ${METADATA}，请 ls ${DATA_ROOT} 确认文件名后改 METADATA"; exit 1; }
[ -f "${PROCESSOR_DIR}/preprocessor_config.json" ] || { echo "[FATAL] ${PROCESSOR_DIR} 缺 preprocessor_config.json"; exit 1; }
[ -f "${PROCESSOR_DIR}/tokenizer_config.json" ] || { echo "[FATAL] ${PROCESSOR_DIR} 缺 tokenizer_config.json"; exit 1; }
for f in model_index.json transformer text_encoder vae; do
  [ -e "${MODEL_ROOT}/${f}" ] || { echo "[FATAL] 缺 ${MODEL_ROOT}/${f}"; exit 1; }
done
python3 - <<'PY'
import pandas as pd, sys
p = "/app/piliang/data/meta_shayue_cleaned.csv"
df = pd.read_csv(p)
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
  --dataset_repeat 5
  --model_id_with_origin_paths "${MODEL_ROOT}:transformer/diffusion_pytorch_model*.safetensors,${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:vae/diffusion_pytorch_model*.safetensors"
  --processor_path "${PROCESSOR_DIR}"
  --learning_rate 1e-4
  --num_epochs 10
  --remove_prefix_in_ckpt "pipe.dit."
  --output_path "${PROJECT_DIR}/models/tongyan"
  --lora_base_model dit
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj"
  --lora_rank 32
  --find_unused_parameters
  --use_gradient_checkpointing
)
echo "[RUN] ${CMD[*]}"
"${CMD[@]}"
