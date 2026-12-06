#!/bin/bash
#SBATCH --job-name=hubert_trans_training
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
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
conda activate cosyvoice_hubert
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

MJ="jaw mouth"
CBEN="eye_blink eye_look eye_shape brow cheek nose"

python main.py --config configs.yaml --mask_categories $MJ \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --beat2_dir $BEAT2/smplxflame_30 \
    --batch_size 4 --num_epochs 500 \
    --checkpoint_dir checkpoints/mouth_jaw_500ep_4bs_no_overlap_hubert_encode

python main.py --config configs.yaml --mask_categories $CBEN \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --beat2_dir $BEAT2/smplxflame_30 \
    --batch_size 8 --num_epochs 500 \
    --checkpoint_dir checkpoints/cben_500ep_8bs_no_overlap_hubert_encode

python main.py --config configs.yaml --mask_categories all \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --beat2_dir $BEAT2/smplxflame_30 \
    --batch_size 8 --num_epochs 500 \
    --checkpoint_dir checkpoints/all_500ep_8bs_no_overlap_hubert_encode
