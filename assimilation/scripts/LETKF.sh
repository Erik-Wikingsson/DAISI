#!/usr/bin/env bash

python3 -m assimilation.assimilate \
    --exp_name LETKF_TEST_RUN \
    --experiment sparse \
    --device cpu \
    --method LETKF \
