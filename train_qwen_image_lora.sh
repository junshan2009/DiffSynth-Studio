#!/usr/bin/env bash
set -e

# ============ 按实际情况修改这三处 ============
PROJECT_DIR="/app/piliang/DiffSynth-Studio-main"
MODEL_ROOT="/app/piliang/models/qwenimage21"
DATA_ROOT="/app/piliang/data"            # 存放图片和 meta_shayue_cleaned.csv 的目录
# =============================================

METADATA_PATH="${DATA_ROOT}/meta_shayue_cleaned.csv"

cd "${PROJECT_DIR}"

# 1) 模型目录自检：缺 processor/tokenizer 配置会直接报 Repo id 错误
for f in model_index.json processor transformer text_encoder vae; do
  if [ ! -e "${MODEL_ROOT}/${f}" ]; then
    echo "[ERROR] 缺少 ${MODEL_ROOT}/${f}，无法加载完整 pipeline" >&2
    exit 1
  fi
done

# 2) 数据集自检：relative 路径会按 cwd(PROJECT_DIR) 解析，因此必须用绝对路径
if [ ! -f "${METADATA_PATH}" ]; then
  echo "[ERROR] 找不到标注文件 ${METADATA_PATH}" >&2
  echo "        请确认 DATA_ROOT，可先用: ls ${DATA_ROOT%/data} 或 find / -name 'meta_shayue_cleaned.csv' 定位" >&2
  exit 1
fi
if [ ! -d "${DATA_ROOT}" ]; then
  echo "[ERROR] 找不到图片目录 ${DATA_ROOT}" >&2
  exit 1
fi
echo "[INFO] metadata: ${METADATA_PATH}"
echo "[INFO] images  : ${DATA_ROOT}"
echo "[INFO] model   : ${MODEL_ROOT}"

accelerate launch examples/qwen_image_21/model_training/train.py \
  --dataset_base_path "${DATA_ROOT}" \
  --dataset_metadata_path "${METADATA_PATH}" \
  --max_pixels 1548576 \
  --dataset_repeat 5 \
  --model_id_with_origin_paths "${MODEL_ROOT}:transformer/diffusion_pytorch_model*.safetensors,${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:vae/diffusion_pytorch_model*.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 10 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${PROJECT_DIR}/models/tongyan" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj" \
  --lora_rank 32 \
  --find_unused_parameters --use_gradient_checkpointing
