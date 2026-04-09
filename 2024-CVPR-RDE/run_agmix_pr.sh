#!/bin/bash
root_dir=${ROOT_DIR:-/root/autodl-tmp}
tau=${TAU:-0.015}
margin=${MARGIN:-0.1}
noisy_rate=${NOISY_RATE:-0.0}
select_ratio=${SELECT_RATIO:-0.3}
loss=${LOSS:-TAL}
DATASET_NAME=${DATASET_NAME:-AGMix-PR}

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
    --num_epoch 60
