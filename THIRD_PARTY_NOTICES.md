# Third-party code and licenses

The original code in this repository is released under the MIT License (see `LICENSE`).
Some folders contain code copied or adapted from third-party projects. That code remains
under its original license, as listed below. The full license texts are in `licenses/`.

## Code included in this repository

### FaceDiffuser (CC BY-NC 4.0)

- Source: <https://github.com/uuembodiedsocialai/FaceDiffuser>
- License: Creative Commons Attribution-NonCommercial 4.0 International (`licenses/CC-BY-NC-4.0.txt`)
- Affected folders:
  - `comparison_table/hubert_gru_FaceDiffuser/`: adapted copy of FaceDiffuser (HuBERT encoder + GRU decoder baseline).
  - `comparison_table/cosyvoice2_gru/`, `comparison_table/speechtokenizer_gru/`, `comparison_table/wavtokenizer_gru/`:
    GRU decoders adapted from FaceDiffuser to take discrete speech tokens as input.

Because of this license, the code in these four folders **may not be used for commercial purposes**.
Each folder contains a `NOTICE.md` describing its provenance.

### HuggingFace Transformers HuBERT implementation (Apache 2.0)

- Source: <https://github.com/huggingface/transformers> (bundled through FaceDiffuser, which borrows it from FaceXHuBERT)
- License: Apache License 2.0 (`licenses/Apache-2.0.txt`)
- Affected folders: `comparison_table/hubert_trans/hubert/`, `comparison_table/hubert_gru_FaceDiffuser/hubert/`
  and `comparison_table/hubert_gru_FaceDiffuser/modeling_hubert.py`. The original copyright headers are kept in each file.

## External dependencies (not included)

The following projects are used by the code but are **not** redistributed here. They must be
installed or cloned separately, and are used under their own licenses:

| Project | Used for | Source |
|---|---|---|
| CosyVoice (incl. Matcha-TTS) | Speech tokenizer (`cosyvoice2_*`), TTS in `avtts/` and `evaluations/avatar_evaluation/` | <https://github.com/FunAudioLLM/CosyVoice> |
| SpeechTokenizer | Speech tokenizer (`speechtokenizer_*`) | <https://github.com/ZhangXInFD/SpeechTokenizer> |
| WavTokenizer | Speech tokenizer (`wavtokenizer_*`) | <https://github.com/jishengpeng/WavTokenizer> |
| SpeechBrain | Speech emotion diarization (`emotion_insert/`) | <https://github.com/speechbrain/speechbrain> |
| WhisperX | Transcription for the text-based emotion source (`emotion_insert/`) | <https://github.com/m-bain/whisperX> |
| Furhat Realtime API | Robot control (`evaluations/furhat_evaluation/`) | <https://docs.furhat.io/> |

## Data

The models are trained and evaluated on the BEAT2 dataset, which is not included and must be
obtained from its authors under its own terms (<https://pantomatrix.github.io/EMAGE/>).
