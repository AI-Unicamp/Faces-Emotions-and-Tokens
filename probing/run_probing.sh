#!/bin/bash
#SBATCH --job-name=probing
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
# Submit from this folder:  mkdir -p logs && sbatch probing.sh
# or run it directly:       bash probing.sh

set -e
eval "$(conda shell.bash hook)"
conda activate cosyvoice
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../comparison_table/data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}
ARKIT=../comparison_table/arkit_to_flame.npy

# Merge the per-split token files into a single file per tokenizer
python merge_tokens.py --input_dir $DATA/beat2/speechtokenizer_tokens \
    --output extracted_tokens/speechtokenizer/utt2speech_token_all.pt
python merge_tokens.py --input_dir $DATA/beat2/wavtokenizer_tokens \
    --output extracted_tokens/wavtokenizer/utt2speech_token_all.pt

# Token probing on the test set
python general_probing.py --tokens_file extracted_tokens/speechtokenizer/utt2speech_token_all.pt \
    --beat2_dir $BEAT2 --arkit_transform $ARKIT --token_fps 50 --split test \
    --output_dir results/speechtokenizer_test_set

python general_probing.py --tokens_file extracted_tokens/wavtokenizer/utt2speech_token_all.pt \
    --beat2_dir $BEAT2 --arkit_transform $ARKIT --token_fps 75 --split test \
    --output_dir results/wavtokenizer_test_set

python general_probing.py --tokens_file $DATA/beat2/cosyvoice2_tokens/utt2speech_token_all.pt \
    --beat2_dir $BEAT2 --arkit_transform $ARKIT --token_fps 25 --split test \
    --output_dir results/cosyvoice2_test_set

# HuBERT: continuous features, quantized into pseudo-tokens with k-means
python extract_hubert_features.py --model_path facebook/hubert-base-ls960 \
    --audio_dir $BEAT2/wave16k --split_csv $BEAT2/train_test_split.csv --output_dir hubert_features
python merge_hubert_parts.py --input_dir hubert_features
python hubert_probing_analysis.py --features_file hubert_features/ \
    --beat2_dir $BEAT2 --arkit_transform $ARKIT --split test \
    --output_dir results/hubert_probing_test_set
