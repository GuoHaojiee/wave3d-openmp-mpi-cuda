#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1
exec ./wave_cuda "$@"
