#!/bin/bash
#SBATCH --job-name=hubert_trans_inference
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
conda activate cosyvoice_hubert
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}

python inference_batch.py \
    --checkpoint checkpoints/mouth_jaw_500ep_4bs_no_overlap_hubert_encode/jaw_mouth_model_epoch_499.pth \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --split test \
    --output_dir results/test_set_mj

python inference_batch.py \
    --checkpoint checkpoints/cben_500ep_8bs_no_overlap_hubert_encode/eye_blink_eye_look_eye_shape_brow_cheek_nose_model_epoch_499.pth \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --split test \
    --output_dir results/test_set_cben

python combine_regions_batch.py --dir1 results/test_set_cben --dir2 results/test_set_mj \
    --output_dir results/test_set_combined

python inference_batch.py \
    --checkpoint checkpoints/all_500ep_8bs_no_overlap_hubert_encode/all_model_epoch_499.pth \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --split test \
    --output_dir results/test_set_all
