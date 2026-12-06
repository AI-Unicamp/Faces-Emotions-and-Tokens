#!/bin/bash
#SBATCH --job-name=hubert_gru_FaceDiffuser_training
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
# Submit from this folder:  mkdir -p logs && sbatch run_training.sh
# or run it directly:       bash run_training.sh

set -e
eval "$(conda shell.bash hook)"
conda activate face_diffuser
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

MJ="jaw mouth"
CBEN="eye_blink eye_look eye_shape brow cheek nose"
# The GRU decoders read their data from $DATA/beat2 (see the README).

# Full-face model, as in the original FaceDiffuser (used in the encoder comparison table)
python main.py --dataset beat2 --data_path $DATA --max_epoch 100 \
    --save_path save/all --result_path results/test_set_all

# Region-specialized models (region-specialized vs. full-face comparison)
python main.py --dataset beat2 --data_path $DATA --max_epoch 100 --use_masking --mask_categories $MJ \
    --save_path save/mj --result_path results/test_set_mj

python main.py --dataset beat2 --data_path $DATA --max_epoch 100 --use_masking --mask_categories $CBEN \
    --save_path save/cben --result_path results/test_set_cben
