#!/usr/bin/env bash
set -e

# ============ 按实际情况修改这两处 ============
PROJECT_DIR="/piliang/DiffSynth-Studio-main"
MODEL_ROOT="/piliang/models/qwenimage21"
# =============================================

cd "${PROJECT_DIR}"

# 本地模型目录自检：缺 processor/tokenizer 配置会直接报 Repo id 错误
for f in model_index.json processor transformer text_encoder vae; do
  if [ ! -e "${MODEL_ROOT}/${f}" ]; then
    echo "[ERROR] 缺少 ${MODEL_ROOT}/${f}，无法加载完整 pipeline" >&2
    exit 1
  fi
done

accelerate launch examples/qwen_image_21/model_training/train.py \
  --dataset_base_path data \
  --dataset_metadata_path data/meta_shayue_cleaned.csv \
  --max_pixels 1548576 \
  --dataset_repeat 5 \
  --model_id_with_origin_paths "${MODEL_ROOT}:transformer/diffusion_pytorch_model*.safetensors,${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:vae/diffusion_pytorch_model*.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 10 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/tongyan" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj" \
  --lora_rank 32 \
  --find_unused_parameters --use_gradient_checkpointing
