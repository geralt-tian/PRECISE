#!/bin/bash
# DINOv2-base computetexttesttext

python run_image_classification_dinov2.py \
    --model_name_or_path facebook/dinov2-base \
    --max_eval_samples 1 \
    --comp \
    --seed 42
