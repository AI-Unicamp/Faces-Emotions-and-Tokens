# Faces, Emotions and Tokens

Code accompanying the master's dissertation **"Token-Based Speech-Driven 3D Expressive Facial Animation"**
(Pedro Rodrigues Corrêa, Paula Dornhofer Paro Costa, Universidade Estadual de Campinas, 2026).

<!-- TODO: add the link to the dissertation in the UNICAMP repository once it is published. -->

The dissertation studies discrete speech tokens as the input representation for speech-driven 3D facial
animation on ARKit blendshapes. This repository contains the scripts used to:

- train and evaluate facial decoders driven by four speech encoders (CosyVoice 2, SpeechTokenizer,
  WavTokenizer and HuBERT), each paired with a Transformer and a GRU decoder, with region-specialized
  decoders for the lower face (jaw and mouth) and the upper face (eyes, brows, cheeks and nose);
- probe how much articulatory information the speech tokens carry;
- generate audio and facial animation from text (AVTTS);
- add time-varying emotional expressions on top of the generated animation, driven by speech emotion
  diarization;
- run the perceptual evaluations on a 3D avatar and on the Furhat robot.

## Repository structure

| Folder | Content | Conda environment |
|---|---|---|
| `comparison_table/cosyvoice2_trans/` | CosyVoice 2 tokens + Transformer decoder (also used by `avtts/` and `emotion_insert/`) | `cosyvoice` |
| `comparison_table/cosyvoice2_gru/` | CosyVoice 2 tokens + GRU decoder | `face_diffuser` |
| `comparison_table/speechtokenizer_trans/` | SpeechTokenizer tokens + Transformer decoder | `speechtokenizer` |
| `comparison_table/speechtokenizer_gru/` | SpeechTokenizer tokens + GRU decoder | `speechtokenizer` |
| `comparison_table/wavtokenizer_trans/` | WavTokenizer tokens + Transformer decoder | `wavtokenizer` |
| `comparison_table/wavtokenizer_gru/` | WavTokenizer tokens + GRU decoder | `wavtokenizer` |
| `comparison_table/hubert_trans/` | HuBERT features + Transformer decoder | `cosyvoice_hubert` |
| `comparison_table/hubert_gru_FaceDiffuser/` | HuBERT features + GRU decoder (FaceDiffuser baseline) | `face_diffuser` |
| `comparison_table/data_preparation/` | BEAT2 preprocessing for the GRU decoders | `face_diffuser` |
| `comparison_table/metrics/` | Objective metrics, paired t-tests and bilabial closure score (BCS) | `cosyvoice` |
| `probing/` | Probing of the articulatory information in tokens and HuBERT features | `cosyvoice` |
| `avtts/` | Text-to-speech + facial animation with CosyVoice 2 | `cosyvoice` |
| `emotion_insert/` | Emotion insertion driven by speech emotion diarization | `cosyvoice_percep` |
| `evaluations/avatar_evaluation/` | Stimulus preparation and web platform for the avatar perceptual test | `cosyvoice_percep` |
| `evaluations/furhat_evaluation/` | Stimulus preparation and web platform for the Furhat intelligibility test | `furhat` (Windows) |
| `environments/` | Conda environment files | |

Most folders contain a `run_*.sh` script with the exact commands. They are SLURM batch scripts, but can
also be run directly with `bash`.

## Installation

Create the conda environments from `environments/` (they were exported on the Linux GPU cluster used
for the dissertation):

```bash
conda env create -f environments/cosyvoice.yml
conda env create -f environments/cosyvoice_hubert.yml
conda env create -f environments/cosyvoice_percep.yml
conda env create -f environments/face_diffuser.yml
conda env create -f environments/speechtokenizer.yml
conda env create -f environments/wavtokenizer.yml
```

The Furhat evaluation ran on a Windows machine connected to the robot; its environment is
`environments/furhat.yml` (`conda env create -f environments/furhat.yml`, on Windows).

The speech tokenizers and some tools are not distributed here and must be obtained separately
(see also `THIRD_PARTY_NOTICES.md`):

| Dependency | Where it is expected |
|---|---|
| [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (with its `third_party/Matcha-TTS` submodule) and the `CosyVoice2-0.5B` model | Repository cloned to `third_party/CosyVoice/`; tokenizer at `comparison_table/cosyvoice2_trans/pretrained_models/CosyVoice2-0.5B/speech_tokenizer_v2.onnx` |
| [SpeechTokenizer](https://github.com/ZhangXInFD/SpeechTokenizer) config and checkpoint | `SpeechTokenizer/config/spt_base_cfg.json` and `pretrained_models/SpeechTokenizer.pt`, relative to the folder where the tokens are extracted |
| [WavTokenizer](https://github.com/jishengpeng/WavTokenizer) code and the `WavTokenizer_small_320_24k_4096` checkpoint | `WavTokenizer/` and `pretrained_models/`, relative to the folder where the tokens are extracted |
| HuBERT (`facebook/hubert-base-ls960`, `facebook/hubert-xlarge-ls960-ft`) | `pretrained_models/hubert/` inside `hubert_trans/` and `hubert_gru_FaceDiffuser/` (`hubert_gru_FaceDiffuser/pre_downloads.sh` downloads them) |
| [SpeechBrain](https://github.com/speechbrain/speechbrain) | Repository cloned to `speechbrain/` at the root of this repository |

## Data

All models are trained and evaluated on the English subset of
[BEAT2](https://pantomatrix.github.io/EMAGE/) (`beat_english_v2.0.0`), with its official train/test split.
The ground-truth FLAME parameters (100 expression + 3 jaw) are mapped to the 51 ARKit blendshapes with
the pseudo-inverse of the linear ARKit-to-FLAME mapping stored in `comparison_table/arkit_to_flame.npy`
(51 x 103).

<!-- TODO: describe how arkit_to_flame.npy (51 x 103) was obtained. -->

The scripts assume the following layout (override it with the `DATA` and `BEAT2` environment variables):

```
comparison_table/
├── arkit_to_flame.npy
└── data/
    ├── BEAT2/beat_english_v2.0.0/      # BEAT2 as downloaded
    │   ├── smplxflame_30/              # ground-truth FLAME parameters (.npz)
    │   ├── wave16k/                    # audio (.wav)
    │   ├── textgrid/                   # word alignments
    │   └── train_test_split.csv
    └── beat2/                          # derived data
        ├── wav/                        # 10 s audio chunks (GRU decoders)
        ├── vertices_npy/               # 10 s FLAME chunks
        ├── vertices_npy_arkit/         # 10 s ARKit chunks (GRU decoder targets)
        ├── train_test_split.csv        # copy of the BEAT2 split
        ├── templates.pkl               # neutral template
        ├── cosyvoice2_tokens/          # utt2speech_token_{train,val,test,all}.pt
        ├── speechtokenizer_tokens/     # {train,val,test}_utt2speech_token.pt
        └── wavtokenizer_tokens/        # {train,val,test}_utt2speech_token.pt
```

The GRU decoders are trained on 10 s chunks of BEAT2. From `comparison_table/`:

```bash
# 10 s chunks of FLAME parameters and audio, named {split}_{utterance}_{chunk},
# plus the neutral template
python data_preparation/beat2_split.py --beat2_dir data/BEAT2/beat_english_v2.0.0 --output_dir data/beat2
cp data/BEAT2/beat_english_v2.0.0/train_test_split.csv data/beat2/

# FLAME -> ARKit targets
python data_preparation/convert_to_arkit.py
```

### Token extraction

Tokens are extracted once, in 30 s chunks, for the train/val/test splits. From `comparison_table/`:

```bash
BEAT2=data/BEAT2/beat_english_v2.0.0

# CosyVoice 2 (environment: cosyvoice)
cd cosyvoice2_trans
python tokenization/create_audio_directory.py --input_dir ../$BEAT2/wave16k \
    --output ../data/beat2/cosyvoice2_tokens/all_speakers.scp
python tokenization/extract_speech_tokens_split.py --wav_dir ../data/beat2/cosyvoice2_tokens/all_speakers.scp \
    --split_csv ../$BEAT2/train_test_split.csv --output_dir ../data/beat2/cosyvoice2_tokens
cd ..

# SpeechTokenizer (environment: speechtokenizer)
cd speechtokenizer_trans
python extract_tokens.py --audio_dir ../$BEAT2/wave16k --split_csv ../$BEAT2/train_test_split.csv \
    --output_dir ../data/beat2/speechtokenizer_tokens
cd ..

# WavTokenizer (environment: wavtokenizer)
cd wavtokenizer_trans
python extract_tokens.py --audio_dir ../$BEAT2/wave16k --split_csv ../$BEAT2/train_test_split.csv \
    --output_dir ../data/beat2/wavtokenizer_tokens
cd ..
```

HuBERT does not need this step: its features are computed on the fly from the audio.

## Encoder comparison

Each model folder in `comparison_table/` contains:

- `run_training.sh`: trains one decoder for the lower face (`jaw mouth`) and one for the upper face
  (`eye_blink eye_look eye_shape brow cheek nose`). For CosyVoice 2 and HuBERT it also trains a single
  full-face decoder, used to compare region-specialized and full-face decoders.
- `run_inference.sh`: predicts the BEAT2 test set with each decoder and merges the two regions into a
  full-face sequence with `combine_regions_batch.py` (output in `results/test_set_combined/`).

For the HuBERT + GRU baseline (FaceDiffuser), the encoder comparison uses the full-face model, as in the
original FaceDiffuser.

Then, in `comparison_table/metrics/`, `run_metrics.sh` computes:

1. the objective metrics of all encoder-decoder pairs (`evaluate_fine.py`);
2. paired t-tests between all pairs of models (`statistics.py`);
3. the comparison between region-specialized and full-face decoders;
4. the bilabial closure score (`bcs_metric.py`), which first fits a lip-distance model on the ground
   truth and then evaluates every model.

Trained checkpoints are not included in this repository.

## Token probing

`probing/run_probing.sh` merges the token files of each split, runs `general_probing.py` on the
SpeechTokenizer, WavTokenizer and CosyVoice 2 tokens of the test set, and runs the equivalent analysis
on HuBERT features quantized with k-means (`extract_hubert_features.py`, `merge_hubert_parts.py`,
`hubert_probing_analysis.py`).

## Audio-visual text-to-speech (AVTTS)

`avtts/run_inference.sh` synthesizes the BEAT2 test set in 10 s chunks with CosyVoice 2 zero-shot TTS
(using the first 10 s of each recording as voice prompt), predicts the facial animation from the
generated tokens with the two region-specialized CosyVoice 2 + Transformer decoders, and computes the
objective metrics against the ground truth.

To animate an arbitrary text, use `avtts/inference_chunks.py`:

```bash
python inference_chunks.py --text "I said, aba." \
    --ref_audio reference.wav --ref_text "Transcription of the reference audio." \
    --model <mouth_jaw_checkpoint.pth> jaw mouth 1.0 \
    --model <upper_face_checkpoint.pth> eye_blink eye_look eye_shape brow cheek nose 1.0 \
    --cosyvoice_model <path to CosyVoice2-0.5B> --output_dir results/demo
```

## Emotion insertion

`emotion_insert/add_emotion.py` runs the CosyVoice 2 + Transformer decoders on an audio file to obtain
the neutral lip-sync sequence, estimates the emotion over time with SpeechBrain speech emotion
diarization (or, with `--emotion_source text`, with a text classifier on a WhisperX transcript) and adds
the corresponding emotion blendshape vectors. From `emotion_insert/`:

```bash
python add_emotion.py --audio speech.wav \
    --model <mouth_jaw_checkpoint.pth> jaw mouth 1.0 \
    --model <upper_face_checkpoint.pth> eye_blink eye_look eye_shape brow cheek nose 1.0 \
    --emotion_vectors emotion_vectors.json --output results/speech_emotional.npz
```

Add `--sed_window 0 --sed_window_ignore_neutral` to apply a single constant emotion instead of a
time-varying one, as in the constant-emotion condition of the perceptual test.

The emotion vectors are defined in `emotion_insert/emotion_vectors.json`: for each emotion detected by
SpeechBrain (happy, sad, angry), the activation of the ARKit blendshapes corresponding to its FACS action
units.

## Perceptual evaluations

### Avatar (`evaluations/avatar_evaluation/`)

- `synth_audios_auto.py`, `cosyvoice2_tts.py`: synthesis of the vowel-consonant-vowel stimuli with CosyVoice.
- `auto_crop_animation_audio.py`, `crop_animation.py`, `audio_padding.py`: cutting the animations and
  audio into individual stimuli and padding the clips before they are fed to the decoder.
- `add_noise_batch.py`: noisy versions of the stimuli.
- `add_emotion_inteli.py`: versions of the stimuli with a fixed emotion over the whole clip.
- `rename_files.py`: renames the rendered videos into the naming scheme expected by the platform.
- `app.py`: Flask web platform of the test (`python app.py --port 5000`; `--teste` runs a short
  version for checking). The participant-facing text is in Portuguese, as presented in the test.
- `plot_evaluation_v3.py`: prosodic analysis of the emotional stimuli.

### Furhat robot (`evaluations/furhat_evaluation/`)

- `add_noise.py`: noisy versions of the stimuli.
- `convert_npz_furhat.py`, `flame_to_arkit.py`: conversion of predicted animations to the Furhat format.
- `blendshapes.py`, `do_send_au_to_furhat_RT.py`, `speech_driven_furhat.sh`: playback on the robot
  through the Furhat Realtime API. The audio server used by `do_send_au_to_furhat_RT.py` is set with the
  `FURHAT_WEB_ROOT` and `FURHAT_FILE_ROOT` environment variables.
- `app.py`: Flask web platform of the intelligibility test (`python app.py --host <furhat ip>`;
  `--sim` simulates the robot and plays the audio locally, `--no-furhat` runs the interface only).
- `confusion_matrix.py`: confusion matrices of the results.

## License

The original code in this repository is released under the [MIT License](LICENSE).

The folders derived from [FaceDiffuser](https://github.com/uuembodiedsocialai/FaceDiffuser)
(`comparison_table/hubert_gru_FaceDiffuser/` and the three `*_gru/` folders) are distributed under the
CC BY-NC 4.0 license and **may not be used for commercial purposes**. See `THIRD_PARTY_NOTICES.md` for
all third-party code and licenses.

## Citation

If you use this code, please cite the dissertation (the "Cite this repository" button on GitHub gives the
reference from `CITATION.cff`):

```bibtex
@mastersthesis{correa2026tokens,
  author = {Corr{\^e}a, Pedro Rodrigues and Costa, Paula Dornhofer Paro},
  title  = {Token-Based Speech-Driven 3D Expressive Facial Animation},
  school = {Universidade Estadual de Campinas},
  year   = {2026}
}
```

## Acknowledgements

This work was partially funded by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior,
Brasil (CAPES), Finance Code 001, and by the São Paulo Research Foundation (FAPESP) under grant
#2024/13098-3.
