#!/usr/bin/env bash
set -e

# ============ 按实际情况修改这几处 ============
PROJECT_DIR="/app/piliang/DiffSynth-Studio-main"
MODEL_ROOT="/app/piliang/models/qwenimage21"
PROCESSOR_DIR="${MODEL_ROOT}/processor"   # 本地 processor 目录（内含 preprocessor_config.json / tokenizer 文件）
DATA_ROOT="/app/piliang/data"
# =============================================

METADATA_PATH="${DATA_ROOT}/meta_shayue_cleaned.csv"

cd "${PROJECT_DIR}"

# 离线环境：禁止 DiffSynth 联网拉取 Qwen/Qwen-Image-2.1 的 processor
export DIFFSYNTH_SKIP_DOWNLOAD=True

# 1) 模型目录自检
for f in model_index.json processor transformer text_encoder vae; do
  if [ ! -e "${MODEL_ROOT}/${f}" ]; then
    echo "[ERROR] 缺少 ${MODEL_ROOT}/${f}" >&2
    exit 1
  fi
done

# 2) processor 目录自检：AutoProcessor 需要有 preprocessor/processor 配置文件与 tokenizer
if [ ! -f "${PROCESSOR_DIR}/preprocessor_config.json" ] && [ ! -f "${PROCESSOR_DIR}/processor_config.json" ]; then
  echo "[ERROR] ${PROCESSOR_DIR} 下没有 preprocessor_config.json / processor_config.json" >&2
  echo "        当前内容：" >&2
  ls -1 "${PROCESSOR_DIR}" >&2
  exit 1
fi
echo "[INFO] processor files:"; ls -1 "${PROCESSOR_DIR}"

# 3) 数据集自检
if [ ! -f "${METADATA_PATH}" ]; then
  echo "[ERROR] 找不到标注文件 ${METADATA_PATH}" >&2
  exit 1
fi
echo "[INFO] metadata: ${METADATA_PATH}"

accelerate launch examples/qwen_image_21/model_training/train.py \
  --dataset_base_path "${DATA_ROOT}" \
  --dataset_metadata_path "${METADATA_PATH}" \
  --max_pixels 1548576 \
  --dataset_repeat 5 \
  --model_id_with_origin_paths "${MODEL_ROOT}:transformer/diffusion_pytorch_model*.safetensors,${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:vae/diffusion_pytorch_model*.safetensors" \
  --processor_path "${PROCESSOR_DIR}" \
  --learning_rate 1e-4 \
  --num_epochs 10 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${PROJECT_DIR}/models/tongyan" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj" \
  --lora_rank 32 \
  --find_unused_parameters --use_gradient_checkpointing
