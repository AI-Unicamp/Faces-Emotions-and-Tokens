#!/bin/bash
#SBATCH --job-name=avtts_inference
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
# Submit from this folder:  mkdir -p logs && sbatch avtts_inference.sh
# or run it directly:       bash avtts_inference.sh

set -e
eval "$(conda shell.bash hook)"
conda activate cosyvoice
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Data locations (see the README, section "Data")
DATA=${DATA:-../comparison_table/data}
BEAT2=${BEAT2:-$DATA/BEAT2/beat_english_v2.0.0}
# Local clone of https://github.com/FunAudioLLM/CosyVoice (with its submodules)
COSYVOICE_DIR=${COSYVOICE_DIR:-../third_party/CosyVoice}
export PYTHONPATH=$COSYVOICE_DIR:$COSYVOICE_DIR/third_party/Matcha-TTS:$PYTHONPATH

CKPT=../comparison_table/cosyvoice2_trans/checkpoints

# Synthesize the BEAT2 test set in 10 s chunks (CosyVoice 2 zero-shot TTS)
# and predict the facial animation with the region-specialized decoders.
python inference_chunks_dataset.py \
    --model $CKPT/mouth_jaw_1000ep_4bs_no_overlap/jaw_mouth_model_epoch_999.pth jaw mouth 1.0 \
    --model $CKPT/cben_1000ep_32bs_no_overlap/eye_blink_eye_look_eye_shape_brow_cheek_nose_model_epoch_999.pth eye_blink eye_look eye_shape brow cheek nose 1.0 \
    --split_csv $BEAT2/train_test_split.csv --textgrid_dir $BEAT2/textgrid --wave_dir $BEAT2/wave16k \
    --split test --chunk_duration 10.0 \
    --cosyvoice_model $COSYVOICE_DIR/pretrained_models/CosyVoice2-0.5B \
    --output_dir results/beat2_test_synth/

# Objective metrics of the synthesized animation against the BEAT2 ground truth
python evaluate_fine.py \
    --pred_path results/beat2_test_synth/blendshapes --pred_ext .npz \
    --gt_path $BEAT2/smplxflame_30 --gt_format flame --flame_transform ../comparison_table/arkit_to_flame.npy \
    --split_csv $BEAT2/train_test_split.csv --split test \
    --output_dir results/beat2_test_synth/metrics
