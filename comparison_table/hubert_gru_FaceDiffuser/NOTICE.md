# Notice

This folder is an adapted copy of **FaceDiffuser** (<https://github.com/uuembodiedsocialai/FaceDiffuser>),
released under the Creative Commons Attribution-NonCommercial 4.0 International License
(see `LICENSE` in this folder). It is used as the HuBERT + GRU baseline of the encoder comparison.
The code in this folder may not be used for commercial purposes.

`README.md`, `LICENSE`, `cog.yaml`, `modeling_hubert.py`, `diffusion/`, `hubert/` and `utils/` are
unchanged from the original repository.

Changes made for this work:

- `data_loader.py`, `main.py`, `models.py`, `utils.py`, `predict.py`, `requirements.txt`: support for the
  BEAT2 dataset with 51 ARKit blendshapes, the official BEAT2 train/test split and region-specific
  blendshape masking; `main.py` also gained a `--test_only` flag.
- Added files: `combine_regions_batch.py`, `convert_to_arkit.py`, `pre_downloads.py`, `pre_downloads.sh`,
  `test_single.py`, `templates.pkl`, `run_training.sh`, `run_inference.sh`.
