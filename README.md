# Klasifikasi Usia Gim Steam dari Screenshot

Proyek ini mengklasifikasikan gim Steam ke tiga kelompok usia (anak, remaja, dewasa) hanya dari screenshot toko. Repo ini memuat dataset (metadata, label, dan anotasi, tanpa file gambar), aplikasi scraper dan anotasi, dashboard prediksi, notebook riset, dan kode eksperimen klasik, deep learning, serta LoRA.

## Hasil Utama

Test macro F1 per gambar pada split tetap Experiment H (1.392 gambar test dari 391 gim), arm `none`, dengan interval 95% dari paired bootstrap per gim. Angka diambil dari `experiments/results/holdout/test_summary.csv` dan `experiments/results/lora/test_summary.csv`.

| Model | Val macro F1 | Test macro F1 [95%] |
| --- | --- | --- |
| PE-Core L-14-336 frozen + logistic regression | 0,825 | 0,798 [0,753; 0,834] |
| PE-Core L-14-336 LoRA | 0,849 | 0,797 [0,754; 0,831] |
| PE-Core B-16 frozen + logistic regression | 0,783 | 0,787 [0,742; 0,823] |
| CLIP ViT-B/16 frozen + logistic regression | 0,760 | 0,775 [0,732; 0,813] |
| ResNet-50 full fine-tuning | 0,756 | 0,704 [0,656; 0,745] |
| LinearSVC pada fitur handcrafted | 0,558 | 0,519 [0,483; 0,559] |
| Baseline kelas terbanyak | 0,216 | 0,216 [0,198; 0,233] |

![Test macro F1 Experiment H](experiments/reports/figures_holdout/test_macro_f1.png)

Tabel lengkap 40 run H dan 27 run L ada di [docs/results.md](docs/results.md).

## Struktur Repo

```
apps/scraper/      FastAPI: scraping Steam, galeri, anotasi buta, export dataset
apps/dashboard/    situs read-only: dataset, halaman riset, prediksi PE-Core B-16
experiments/       data, split, kode, dan hasil eksperimen (jalankan perintah dari folder ini)
notebooks/         notebook riset mandiri untuk Colab
scripts/           unduh ulang screenshot dari Steam
docs/              dataset card, metodologi, hasil
```

## Dataset

`experiments/dataset/` adalah export 17 Oktober 2026: 3.056 gim berating PEGI atau ESRB dan 15.243 screenshot (hingga 5 per gim). `experiments/dataset_v2/` menambah label `label_v2` dan target gambar `visual_age_v2`. `experiments/dataset_v3/` menambah screenshot gim dewasa untuk data latih (total 17.152 baris). Rinciannya di [docs/dataset.md](docs/dataset.md).

Screenshot tidak ada di repo karena hak ciptanya milik developer atau publisher. Ada dua cara mendapatkannya:

1. Unduh ulang dari Steam dan cek pHash tiap file:
   ```
   pip install pillow imagehash
   python scripts/download_screenshots.py
   python scripts/download_screenshots.py --csv experiments/dataset_v3/export_20261029/images.csv --out experiments/dataset_v3
   ```
   Pada uji 50 screenshot acak (5 Desember 2026), 50 dari 50 cocok dengan pHash tersimpan. URL Steam bisa berubah, jadi file yang hilang atau berbeda dilaporkan.
2. Zip export lengkap yang dipakai notebook (1,24 GB, sama byte per byte): <https://hephagamepredict.farhankf.my.id/dataset/download/dataset_20261125_102221.zip>.

## Cara Cepat

Notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blazing-Falcon/klasifikasi-usia-gim/blob/main/notebooks/notebook_riset_lengkap.ipynb)

Eksperimen:

```
cd experiments
python -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dl.txt -r requirements-lora.txt
```

Urutan perintah Experiment H dan L ada di [experiments/README.md](experiments/README.md).

Dashboard dengan Docker:

```
cd apps/dashboard
cp config.example.yaml config.yaml
docker compose up --build
```

Detail data dan bundle model ada di [apps/dashboard/README.md](apps/dashboard/README.md). Scraper dijelaskan di [apps/scraper/README.md](apps/scraper/README.md).

## Model

Bobot model tidak disimpan di git. Bundle PE-Core B-16 untuk dashboard dan export LoRA PE-Core L-14-336 dibagikan lewat halaman [Releases](https://github.com/Blazing-Falcon/klasifikasi-usia-gim/releases). Ekstrak bundle B-16 ke `apps/dashboard/data/bundles/pe_core_b16/`; dashboard memeriksa checksum setiap file saat start.

## Batasan

- Target adalah `visual_age_v2`, yaitu usia visual dari anotasi screenshot, bukan rating resmi PEGI atau ESRB.
- Kelas dewasa kecil: 110 dari 1.392 gambar test.
- Test set Experiment H dibuka dua kali: sekali untuk H dan sekali untuk L. Angka L karena itu tidak sepenuhnya independen dari hasil H.
- PE-Core L-14-336 ditambahkan ke Experiment L setelah rencana awal ditetapkan, dengan konfigurasi yang dipilih dari hasil validasi B-16.

## Riwayat Eksperimen

Sebelum Experiment H, proyek menjalankan Experiment 1 (v1 sampai v4, fitur handcrafted dengan cross-validation bersarang per grup developer), ambang per gim dan per gambar, augmentasi dewasa, dan E5 (CNN dan frozen embedding dengan cross-validation). Kodenya ada di `experiments/src/` dan `experiments/dl/` dan dipakai ulang oleh H dan L; hasil lamanya tidak disertakan.

## Lisensi

Kode berlisensi MIT. Label, anotasi, dan metadata turunan berlisensi CC BY 4.0. Lihat [LICENSE](LICENSE). Screenshot dan metadata toko tetap milik pemiliknya masing-masing. PE-Core berlisensi Apache 2.0 dari Meta; bobot turunan menyertakan lisensi dan atribusinya.
