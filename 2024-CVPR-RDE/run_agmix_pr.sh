#!/bin/bash
root_dir=${ROOT_DIR:-/root/autodl-tmp}
tau=${TAU:-0.015}
margin=${MARGIN:-0.1}
noisy_rate=${NOISY_RATE:-0.0}
select_ratio=${SELECT_RATIO:-0.3}
loss=${LOSS:-TAL}
DATASET_NAME=${DATASET_NAME:-AGMix-PR}

swanlab_args=()
if [ "${USE_SWANLAB:-0}" = "1" ]; then
    swanlab_args+=(--use_swanlab)
    swanlab_args+=(--swanlab_project "${SWANLAB_PROJECT:-RDE-AGMixPR}")
    swanlab_args+=(--swanlab_workspace "${SWANLAB_WORKSPACE:-}")
    swanlab_args+=(--swanlab_experiment_name "${SWANLAB_EXPERIMENT_NAME:-}")
    swanlab_args+=(--swanlab_description "${SWANLAB_DESCRIPTION:-}")
    swanlab_args+=(--swanlab_mode "${SWANLAB_MODE:-cloud}")
    if [ -n "${SWANLAB_API_KEY:-}" ]; then
        swanlab_args+=(--swanlab_api_key "${SWANLAB_API_KEY}")
    fi
fi

noisy_file=./noiseindex/${DATASET_NAME}_${noisy_rate}.npy
CUDA_VISIBLE_DEVICES=0 \
    python train.py \
    --noisy_rate $noisy_rate \
    --noisy_file $noisy_file \
    --name RDE \
    --img_aug \
    --txt_aug \
    --batch_size 64 \
    --select_ratio $select_ratio \
    --tau $tau \
    --root_dir $root_dir \
    --output_dir run_logs \
    --margin $margin \
    --dataset_name $DATASET_NAME \
    --loss_names ${loss}+sr${select_ratio}_tau${tau}_margin${margin}_n${noisy_rate} \
    --num_epoch 60 \
    "${swanlab_args[@]}"
