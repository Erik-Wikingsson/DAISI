#!/bin/bash

name="b_loss"
PYTHONPATH=$(pwd) python3 unconditional_generation/trainer.py \
    --wandb_run_name ${name} \
    --target_fn b_loss \
    --nx 64 \
    --batch_size 64 \
    --learning_rate 1e-3 \
    --weight_decay 1e-4 \
    --num_epochs 50 \
    --channels 32 \
