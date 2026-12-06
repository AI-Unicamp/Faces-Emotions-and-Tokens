#!/bin/bash
#SBATCH --job-name=wavtokenizer_gru_training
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
conda activate wavtokenizer
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

MJ="jaw mouth"
CBEN="eye_blink eye_look eye_shape brow cheek nose"
# The GRU decoders read their data from $DATA/beat2 (see the README).

python main_adapt.py --dataset beat2 --data_path $DATA --use_wavtokenizer --token_path wavtokenizer_tokens/ \
    --use_masking --mask_categories $MJ --max_epoch 100 --save_path save/mj_100ep_GRU_WAV

python main_adapt.py --dataset beat2 --data_path $DATA --use_wavtokenizer --token_path wavtokenizer_tokens/ \
    --use_masking --mask_categories $CBEN --max_epoch 100 --save_path save/cben_100ep_GRU_WAV
