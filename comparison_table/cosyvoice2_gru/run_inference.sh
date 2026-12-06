#!/bin/bash
#SBATCH --job-name=cosyvoice2_gru_inference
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
TOKENS=$DATA/beat2/cosyvoice2_tokens

python inference_batch.py --tokens $TOKENS/utt2speech_token_test.pt \
    --save_path save/mj_100ep_GRU_COSY --epoch 100 --output_dir results/test_set_mj

python inference_batch.py --tokens $TOKENS/utt2speech_token_test.pt \
    --save_path save/cben_100ep_GRU_COSY --epoch 100 --output_dir results/test_set_cben

python combine_regions_batch.py --dir1 results/test_set_cben --dir2 results/test_set_mj \
    --output_dir results/test_set_combined

python inference_batch.py --tokens $TOKENS/utt2speech_token_test.pt \
    --save_path save/all_100ep_GRU_COSY --epoch 100 --output_dir results/test_set_all
