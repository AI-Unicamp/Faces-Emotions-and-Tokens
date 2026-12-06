#!/bin/bash
#SBATCH --job-name=speechtokenizer_trans_training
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
conda activate speechtokenizer
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

MJ="jaw mouth"
CBEN="eye_blink eye_look eye_shape brow cheek nose"
TOKENS=$DATA/beat2/speechtokenizer_tokens

python main.py --config configs.yaml --mask_categories $MJ \
    --train_tokens $TOKENS/train_utt2speech_token.pt --val_tokens $TOKENS/val_utt2speech_token.pt \
    --beat2_dir $BEAT2/smplxflame_30 --batch_size 32 --num_epochs 1000 \
    --checkpoint_dir checkpoints/mj_32bs --log_dir logs_speechtokenizer/mj_32bs

python main.py --config configs.yaml --mask_categories $CBEN \
    --train_tokens $TOKENS/train_utt2speech_token.pt --val_tokens $TOKENS/val_utt2speech_token.pt \
    --beat2_dir $BEAT2/smplxflame_30 --batch_size 32 --num_epochs 1000 \
    --checkpoint_dir checkpoints/cben_32bs --log_dir logs_speechtokenizer/cben_32bs
