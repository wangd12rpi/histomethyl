# Evaluation Scripts

Use these scripts from the repository root after installing the package and external model dependencies.

```bash
python experiments/evaluation/embed.py --config experiments/eval_configs/embed.yaml
python experiments/evaluation/evaluate.py
```

`embed.py` builds reusable per-slide embedding caches. `evaluate.py` trains downstream classification and survival heads from those caches. `dnameth_beta_pred.py` is a separate beta-value prediction workflow with its main settings defined at the top of the file.

Edit the YAML files in `experiments/eval_configs/` before running on a new dataset.
