#!/bin/bash
#SBATCH --job-name=metrics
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
# Submit from this folder:  mkdir -p logs && sbatch metrics.sh
# or run it directly:       bash metrics.sh

set -e
eval "$(conda shell.bash hook)"
conda activate cosyvoice
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}
ARKIT=../arkit_to_flame.npy
mkdir -p results

# 1. Objective metrics (LVE, jitter, ...) of every encoder-decoder pair on the BEAT2 test set
python evaluate_fine.py \
    --models \
        "hubert_gru::../hubert_gru_FaceDiffuser/results/test_set_all::.npy" \
        "hubert_trans::../hubert_trans/results/test_set_combined::.npz" \
        "speechtokenizer_gru::../speechtokenizer_gru/results/test_set_combined::.npy" \
        "speechtokenizer_trans::../speechtokenizer_trans/results/test_set_combined::.npz" \
        "wavtokenizer_gru::../wavtokenizer_gru/results/test_set_combined::.npy" \
        "wavtokenizer_trans::../wavtokenizer_trans/results/test_set_combined::.npz" \
        "cosyvoice2_gru::../cosyvoice2_gru/results/test_set_combined::.npy" \
        "cosyvoice2_trans::../cosyvoice2_trans/results/test_set_combined::.npz" \
    --gt_path $BEAT2/smplxflame_30 --flame_transform $ARKIT --split_csv $BEAT2/train_test_split.csv \
    --output_csv results/results_final.csv

# 2. Paired t-tests between models
python statistics.py --results_csv results/results_final.csv

# 3. Region-specialized vs. full-face decoders
python evaluate_fine.py \
    --models \
        "cosyvoice2_trans_combined::../cosyvoice2_trans/results/test_set_combined::.npz" \
        "cosyvoice2_trans_all::../cosyvoice2_trans/results/test_set_all::.npz" \
        "cosyvoice2_gru_combined::../cosyvoice2_gru/results/test_set_combined::.npy" \
        "cosyvoice2_gru_all::../cosyvoice2_gru/results/test_set_all::.npy" \
        "hubert_trans_combined::../hubert_trans/results/test_set_combined::.npz" \
        "hubert_trans_all::../hubert_trans/results/test_set_all::.npz" \
        "hubert_gru_combined::../hubert_gru_FaceDiffuser/results/test_set_combined::.npy" \
        "hubert_gru_all::../hubert_gru_FaceDiffuser/results/test_set_all::.npy" \
    --gt_path $BEAT2/smplxflame_30 --flame_transform $ARKIT --split_csv $BEAT2/train_test_split.csv \
    --output_csv results/results_combined_vs_all.csv

# 4. Bilabial closure score (BCS)
#    fit: learns the lip-distance model and closure threshold from the ground truth
python bcs_metric.py fit \
    --gt-flame-dir $BEAT2/smplxflame_30 --textgrid-dir $BEAT2/textgrid --arkit-transform $ARKIT \
    --threshold-percentile 70.0 --save-path results/lip_distance_model_70.pkl \
    --test-stems-from ../cosyvoice2_trans/results/test_set_combined

#    eval: a ":10" suffix marks predictions stored in 10 s chunks (HuBERT-based models)
python bcs_metric.py eval \
    --gt-flame-dir $BEAT2/smplxflame_30 --textgrid-dir $BEAT2/textgrid --arkit-transform $ARKIT \
    --lip-model-path results/lip_distance_model_70.pkl \
    --pred-dirs \
        cosyvoice2_trans:../cosyvoice2_trans/results/test_set_combined \
        cosyvoice2_gru:../cosyvoice2_gru/results/test_set_combined \
        hubert_trans:../hubert_trans/results/test_set_combined \
        hubert_gru:../hubert_gru_FaceDiffuser/results/test_set_all:10 \
        wavtokenizer_trans:../wavtokenizer_trans/results/test_set_combined \
        wavtokenizer_gru:../wavtokenizer_gru/results/test_set_combined \
        speechtokenizer_trans:../speechtokenizer_trans/results/test_set_combined \
        speechtokenizer_gru:../speechtokenizer_gru/results/test_set_combined \
    --chunk-duration 30.0 --output results/bilabial_results_70.json
