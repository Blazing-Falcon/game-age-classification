# Metodologi

## Alur

Proyek mengikuti alur KDD: pengumpulan data dari Steam, seleksi gim dan screenshot, anotasi, transformasi (fitur handcrafted, embedding, input piksel), pemodelan, dan evaluasi pada test set yang dibuka sekali per eksperimen.

## Target

Unit prediksi adalah satu screenshot. Targetnya `visual_age_v2` (anak, remaja, dewasa) dari anotasi visual, bukan rating PEGI atau ESRB gim. Kumpulan target berisi 6.955 gambar dari 2.107 gim (lihat [dataset.md](dataset.md)).

## Experiment H: Satu Split Tetap untuk Semua Model

Aturan berikut ditulis dan di-commit sebelum model H pertama dilatih.

- Split: `experiments/splits/holdout_split.csv`, SHA-256 `41c95f89bb575937d538858d78c7e118aa1ab3ed95b8aea245ac0cfae0b11a29`, dibuat oleh `python -m holdout.split`. Test adalah lipatan 0 dari `StratifiedGroupKFold(5, shuffle=True, random_state=20261123)` per `cv_group`; validation adalah lipatan 0 dari `StratifiedGroupKFold(7, ...)` pada sisanya.
- Ukuran: train 4.768 gambar, validation 795, test 1.392 (391 gim). Tidak ada `cv_group` di dua peran.
- Dua arm data latih: `none` (gambar asli) dan `aug` (gambar asli plus 754 salinan augmentasi tersimpan, 2 per gambar dewasa latih: flip, crop, kecerahan dan kontras, kompresi ulang JPEG). Validation dan test hanya berisi gambar asli.
- 40 run: 16 model klasik pada 3.367 fitur handcrafted (dummy, LinearSVC, SVC RBF, logistic regression, random forest, HistGB, KNN, Gaussian NB), 14 head logistic regression pada frozen embedding (MobileNetV3-L, ResNet-50, VGG16, VGG16 fc7, PE-Core B-16, PE-Core L-14-336, CLIP ViT-B/16), 2 CNN kecil konfigurasi tetap, 2 CNN kecil dengan 12 konfigurasi, dan 6 full fine-tuning (MobileNetV3-L, ResNet-50, VGG16).
- Seleksi: setiap run hanya dilatih pada train dan memilih konfigurasi berdasarkan validation macro F1; seri dimenangkan konfigurasi pertama dalam urutan grid. Jaringan menyimpan bobot dari epoch dengan validation macro F1 terbaik. Tidak ada refit pada train ditambah validation.
- Test set tidak dipakai untuk pilihan apa pun. Gambar test diprediksi tanpa kolom target, prediksi disimpan per run, dan daftar konfigurasi terpilih di-commit sebelum target test dibaca.
- Skoring sekali: `python -m holdout.score` membaca target test untuk pertama kali, mencatat waktunya di `results/holdout/test_opening.json`, lalu menghitung accuracy, macro precision, recall, dan F1 serta metrik per kelas.
- Interval: paired bootstrap per gim (391 gim test, 2.000 resample, seed 20261123), resample yang sama untuk semua run. Tidak ada gerbang dan tidak ada satu pemenang; dengan 40 run pada satu test set, interval bersifat deskriptif.

## Experiment L: LoRA pada Split H

- Data dan arm sama dengan H, tanpa transformasi acak.
- Backbone dibekukan; adapter LoRA (alpha 2r, dropout 0,1) dipasang pada proyeksi `qkv` PE-Core atau konvolusi grup pertama CNN. Head linear di-warm-start dari head frozen H, sehingga epoch 0 sama dengan model frozen H.
- Grid: PE-Core B-16 r {8, 16} x lr {1e-4, 3e-4}, maksimal 8 epoch, patience 3; CNN r 16 x lr {3e-4, 1e-3}, maksimal 25 epoch, patience 5. AdamW, weight decay 1e-4, batch efektif 32, fp16.
- Seleksi per run dengan validation macro F1 (epoch 0 ikut dihitung), lalu test dibuka sekali untuk L dengan bootstrap yang sama seperti H.

## Penyimpangan dari Rencana

- Test set H dibuka dua kali: sekali untuk Experiment H (23 November 2026 UTC) dan sekali untuk Experiment L (2 Desember 2026 UTC). Hasil H sudah diketahui saat L dirancang, sehingga angka test L tidak sepenuhnya independen.
- PE-Core L-14-336 ditambahkan ke Experiment L setelah rencana L ditetapkan dan setelah 20 training awal selesai. Konfigurasinya (r 8, lr 1e-4) adalah konfigurasi B-16 dengan rata-rata validation macro F1 terbaik, jadi dipilih dengan hasil validasi B-16 di depan mata; test set tidak berperan dalam pilihan itu. Grid lengkap untuk L-14-336 tidak dijalankan.
- Pengukuran waktu satu epoch sebelum training H dilewati; perkiraan durasi memakai log GPU E5.
- Daftar model H ditetapkan setelah hasil E5 diketahui, dan 262 gambar test H juga pernah ada di test set lama.
