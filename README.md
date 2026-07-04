# vpt-net-pianoval

Code and PianoVal materials for reproducing the results of **VPT-Net: An Efficient High-Resolution CNN for Visual Piano Transcription**.

This repository contains the VPT-Net model definition, the article checkpoint, result tables, and metadata needed to reproduce the manuscript comparisons. Raw PianoVal videos are intentionally not stored in GitHub. They are prepared for a DOI-based Zenodo dataset deposit and should be cited separately when available.

## Contents

- `src/vptnet_model.py`: standalone VPT-Net architecture used by the article checkpoint.
- `src/evaluation.py`: onset post-processing and `mir_eval` evaluation helpers.
- `models/mymod_e6_7641.pt`: VPT-Net checkpoint used for the thesis/article result.
- `results/`: article result CSVs and numeric claim trace.
- `data/PianoVal/midi/`: PianoVal MIDI files.
- `zenodo/`: PianoVal manifest and metadata draft for dataset deposit.

## Smoke check

```bash
pip install -r requirements.txt
python scripts/smoke_check.py
```

Expected output: the checkpoint loads, parameter count is printed, and a dummy input returns an output with shape `(1, 88)`.

## Dataset

See `DATASET.md`. PianoVal should be distributed through a citable dataset repository such as Zenodo. The local Zenodo-ready archive is generated outside this Git repository by the release builder.
