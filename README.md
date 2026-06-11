# HistoMethyl

HistoMethyl is a methylation-aware pathology foundation model for whole-slide H&E images. This repository contains the public evaluation and inference code only. It includes the model architecture needed to load released HistoMethyl checkpoints, build slide embeddings, and train downstream task heads for mutation, morphology, receptor status, survival, and DNA methylation beta-value prediction.

Pretraining code, paper plotting code, logs, checkpoints, generated outputs, and private data files are intentionally excluded.

## Repository Layout

```text
src/hescape/
  models/                 Model architecture and image encoder wrappers
  evaluation/             Sample index loading and embedding extractors

experiments/evaluation/
  embed.py                Build per-slide embedding caches
  evaluate.py             Train/evaluate downstream classification and survival heads
  dnameth_beta_pred.py    Train/evaluate DNAm beta-value prediction heads
  utils/                  Metrics, labels, task expansion, cache loading

experiments/eval_configs/
  embed.yaml              Template for checkpoint embedding
  evaluate.yaml           Template for downstream evaluation

data/example_index.jsonl  Minimal manifest schema example
```

## Installation

Create an environment and install this repository:

```bash
git clone https://github.com/wangd12rpi/histomethyl.git
cd histomethyl
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Install the external model packages used by the encoders. The exact install route depends on your environment and model access permissions:

```bash
# Examples. Replace paths or URLs with your local copies.
pip install -e /path/to/prov-gigapath
pip install -e /path/to/trident
pip install -e /path/to/CpGPT
```

You also need access to the gated model weights used by the selected encoder, for example Prov-GigaPath, CONCH/FEATHER, or TITAN through their upstream providers.

## Local Dependency Layout

Place CpGPT assets under:

```text
data/cpgpt_files/
  dependencies/
    human/
    model/
      config/large.yaml
      vocab/large.json
      weights/large.ckpt
  data/
```

This is the default path used by the release configs. You can override it with:

```bash
export HISTOMETHYL_CPGPT_ROOT=/path/to/cpgpt_files
```

Released HistoMethyl checkpoints are hosted on Hugging Face at [wangd12/HistoMethyl](https://huggingface.co/wangd12/HistoMethyl). One checkpoint is provided for each backbone:

- `histomethyl_feather.ckpt`
- `histomethyl_feather_hparams.yaml`
- `histomethyl_gigapath.ckpt`
- `histomethyl_gigapath_hparams.yaml`

After download, place the checkpoint and matching hparams file for the backbone you want to run, for example:

```text
checkpoints/
  histomethyl_feather.ckpt
  histomethyl_feather_hparams.yaml
  histomethyl_gigapath.ckpt
  histomethyl_gigapath_hparams.yaml
```

Then edit `experiments/eval_configs/embed.yaml` if your filenames or paths differ.

## Input Manifest

Evaluation uses a JSONL manifest. Each line is one slide/sample. See `data/example_index.jsonl` for the expected shape. The most important fields are:

```json
{
  "project_id": "TCGA-EXAMPLE",
  "case_submitter_id": "CASE-001",
  "sample_submitter_id": "CASE-001-01A",
  "slide": {
    "local_path": "raw/CASE-001/CASE-001.svs",
    "tile_local_path": "raw/CASE-001/tiles/output/CASE-001.svs",
    "slide_qc": {"percent_tumor_cells": 90}
  },
  "methylation_beta": {
    "local_path": "raw/CASE-001/methylation_beta.tsv"
  },
  "labels": {
    "mutations": {"TP53": true},
    "survival": {"os_time": 365, "os_event": 1}
  },
  "diagnosis": {"morphology": "8140/3"}
}
```

`slide.tile_local_path` should point to the tiled WSI folder consumed by the image encoders. The raw slide and methylation file paths are resolved relative to `dataset.root_dir` in the YAML config.

## Build Slide Embeddings

Edit `experiments/eval_configs/embed.yaml` to point to your manifest, tiled slide root, checkpoint, and hparams file. Then run:

```bash
python experiments/evaluation/embed.py --config experiments/eval_configs/embed.yaml
```

Embeddings are written under:

```text
experiments/evaluation/cache/<model_name>/<embedder_name>/
  <sample_id>.pt
  manifest.jsonl
```

The script skips samples already present in the cache, so it can be resumed.

## Train Downstream Heads

Edit `experiments/eval_configs/evaluate.yaml` to define task labels and filters for your manifest. Then run:

```bash
python experiments/evaluation/evaluate.py
```

Results are written to:

```text
experiments/evaluation/outputs/
```

The default config contains disabled example tasks. Set `enabled: true` or add your own task blocks.

## DNAm Beta-Value Prediction

The beta-value prediction script trains a regression head from slide embeddings to selected CpG beta values:

```bash
python experiments/evaluation/dnameth_beta_pred.py
```

Before using it, review the constants at the top of the script and set the manifest, project filters, checkpoint/cache paths, and site-selection settings for your data.

## Notes

- This release does not include pretraining scripts.
- This release does not include paper plotting scripts or generated figures.
- Checkpoints, caches, tiled slides, raw WSIs, CpGPT assets, and generated outputs are ignored by git.
- If you use GigaPath, TRIDENT, CONCH, FEATHER, TITAN, or CpGPT, follow their licenses and model access requirements.
