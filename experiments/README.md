# Eksperimen

Semua perintah dijalankan dari folder ini. `src/common.py` dan `dl/common.py` mencari data relatif terhadap folder ini, dan kolom `file` di `dataset_v3/images_v3.csv` berisi path seperti `dataset/images/...`.

## Persiapan

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt                 # klasik
.venv/bin/pip install -r requirements-dl.txt --extra-index-url https://download.pytorch.org/whl/cu134
.venv/bin/pip install -r requirements-lora.txt            # Experiment L
```

Screenshot harus ada di `dataset/images/` dan `dataset_v3/images/` (lihat README di root repo). Cache, run, dan bobot ditulis ke `cache/`, `runs/`, dan `models/`, yang tidak masuk git.

## Isi

| Folder | Isi |
| --- | --- |
| `dataset/`, `dataset_v2/`, `dataset_v3/` | Metadata, label, anotasi (lihat `docs/dataset.md`) |
| `splits/` | Lipatan CV lama dan split tetap H (`holdout_split.csv`, `README_holdout.md`) |
| `src/` | Fitur handcrafted, model klasik dengan CV bersarang, augmentasi, ambang per gim (Experiment 1) |
| `dl/` | Inti deep learning E5: cache piksel, model, training yang bisa dilanjutkan, frozen embedding |
| `holdout/` | Experiment H |
| `lora/` | Experiment L |
| `configs/`, `features/` | Grid T3 dan grup fitur |
| `results/holdout/`, `results/lora/` | Hasil per run, prediksi test, ringkasan, bootstrap |
| `reports/figures_holdout/`, `reports/figures_lora/` | Figur |

## Experiment H

```
python -m holdout.split                 # membuat ulang split dan mencetak SHA-256-nya
python -m holdout.augment all           # parameter augmentasi, salinan, fitur, cache, embedding
python -m holdout.classical             # 16 run klasik
python -m holdout.heads                 # 14 head pada frozen embedding
python -m holdout.run --all             # T2, T3, T4 (GPU)
python -m holdout.selection             # results/holdout/selection.json
python -m holdout.score                 # membuka test sekali
python -m holdout.report && python -m holdout.summary
```

## Experiment L

```
python -m lora.prepare cache --backbone pe_core_b16
python -m lora.prepare parity --backbone pe_core_b16
python -m lora.warmstart refit && python -m lora.warmstart epoch0
python -m lora.run                      # semua backbone dan arm (GPU)
python -m lora.selection
python -m lora.score                    # pembukaan kedua test set H
python -m lora.summary
```

Modul yang menerima argumen menjelaskannya lewat `--help`. Pembukaan test dijaga: `holdout.score` dan `lora.score` menolak berjalan bila hasil test sudah ada.
