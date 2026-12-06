#!/bin/bash
# Play a predicted animation on the Furhat robot.
#
# 1. Convert a predicted blendshape sequence (.npz, 30 fps) to the Furhat text format
# 2. Send it to the robot together with the matching audio
#
# Usage: bash speech_driven_furhat.sh <prediction.npz> <audio.wav> [furhat_host]

set -e
NPZ=$1
WAV=$2
HOST=${3:-127.0.0.1}
TXT=${NPZ%.npz}.txt

python convert_npz_furhat.py --input_npz "$NPZ" --output_txt "$TXT" --fps 30
python blendshapes.py --host "$HOST" --src "$TXT" --wav "$WAV"
