#!/bin/bash
#SBATCH --job-name=hubert_gru_FaceDiffuser_inference
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=23:00:00
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s
#SBATCH --cpus-per-task=20
#
# SLURM resources (partition, time, memory) reflect the cluster used in the
# dissertation; adapt them to your own cluster.
#
# Submit from this folder:  mkdir -p logs && sbatch run_inference.sh
# or run it directly:       bash run_inference.sh

set -e
eval "$(conda shell.bash hook)"
conda activate face_diffuser
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

MJ="jaw mouth"
CBEN="eye_blink eye_look eye_shape brow cheek nose"
# run_training.sh already writes the test-set predictions after training.
# This script regenerates them from the saved checkpoints (--test_only).

python main.py --dataset beat2 --data_path $DATA --max_epoch 100 --test_only \
    --save_path save/all --result_path results/test_set_all

python main.py --dataset beat2 --data_path $DATA --max_epoch 100 --test_only --use_masking --mask_categories $MJ \
    --save_path save/mj --result_path results/test_set_mj

python main.py --dataset beat2 --data_path $DATA --max_epoch 100 --test_only --use_masking --mask_categories $CBEN \
    --save_path save/cben --result_path results/test_set_cben

python combine_regions_batch.py --dir1 results/test_set_cben --dir2 results/test_set_mj \
    --output_dir results/test_set_combined
