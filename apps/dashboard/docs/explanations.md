# Explanations

Predict can show which parts of a screenshot pushed the model toward each age group, with
Grad-CAM or LIME.

## How It Works

`POST /predict/explain` takes one screenshot, the model key and a method, and returns one
transparent PNG overlay per age group. Nothing is stored, so the browser sends the file again.
Grad-CAM uses the last residual stage of ResNet-50 and the last transformer block of PE-Core.
LIME perturbs SLIC superpixels of the model input; `predict.lime` in `config.yaml` sets
`n_segments`, `num_samples`, `batch_size`, `random_state` and `top_k`. The model is locked
during an explanation, so `num_samples` bounds how long other visitors wait.

## Checking the Maps

```sh
.venv/bin/python -m scripts.xai_eval
```

`scripts.xai_eval` checks whether the Grad-CAM and LIME maps are faithful and writes
`research/xai/results.json`, which the Explainability page reads, with its manifest entry. It uses
the first five screenshots of games that no served model was trained on and takes about three
hours on 6 CPU cores. Finished screenshots are cached in `data/xai/`, so an interrupted run
continues where it stopped. Inspection overlays go to `data/xai/overlays/`.
