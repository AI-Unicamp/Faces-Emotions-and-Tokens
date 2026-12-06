#!/bin/bash
#SBATCH --job-name=wavtokenizer_trans_inference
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
conda activate wavtokenizer
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}
TOKENS=$DATA/beat2/wavtokenizer_tokens

python inference_batch.py \
    --checkpoint checkpoints/mouth_jaw_wavtokenizer_1000ep/jaw_mouth_model_epoch_999.pth \
    --tokens $TOKENS/test_utt2speech_token.pt --output_dir results/test_set_mj

python inference_batch.py \
    --checkpoint checkpoints/cben_wavtokenizer_1000ep/eye_blink_eye_look_eye_shape_brow_cheek_nose_model_epoch_999.pth \
    --tokens $TOKENS/test_utt2speech_token.pt --output_dir results/test_set_cben

python combine_regions_batch.py --dir1 results/test_set_cben --dir2 results/test_set_mj \
    --output_dir results/test_set_combined
