#!/usr/bin/env bash

python3 -m assimilation.assimilate \
    --exp_name "DAISI_TEST_RUN" \
    --experiment "sparse" \
    --guide_method "MMPS" \
    --noise "invert" \
    --euler_steps 100 \
    --eps 0.03 \
    --invert_steps 100 \
    --invert_eps 0.03 \
    --tmin 0.3 \
    --guidance_strength 1.0
