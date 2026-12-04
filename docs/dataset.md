# Dataset Card

## Ringkasan

Gim Steam berating PEGI atau ESRB, dikelompokkan ke anak, remaja, dan dewasa, beserta screenshot toko dan anotasi visual per screenshot. Dikumpulkan dengan aplikasi di `apps/scraper/`. Repo ini hanya memuat metadata, label, anotasi, dan split; file gambar tidak disertakan.

## Sumber

- SteamSpy `request=all` untuk daftar kandidat app ID (9.959 app ID).
- Steam Store `appdetails` (region `us`, bahasa `english`) untuk detail, rating, dan URL screenshot.
- Export pertama: `dataset_20261017_040113`. Export kedua dengan screenshot dewasa tambahan: `dataset_20261029_150141`.

## Folder

| Folder | Isi |
| --- | --- |
| `experiments/dataset/` | Export 17 Oktober 2026: `games.csv` (3.056 gim), `images.csv` (15.243 screenshot, hingga 5 per gim), `annotations_games.csv`, `annotations_images.csv`, `games_all.csv` (semua app ID yang di-scrape), `funnel.csv`, `manifest.json`, README export |
| `experiments/dataset_v2/` | Lapisan turunan: `games_v2.csv` dengan `label_v2`, `images_v2.csv` dengan tag per screenshot, `visual_age_v2`, dan `in_target_v2` |
| `experiments/dataset_v3/` | `images_v3.csv` (17.152 baris: 15.243 baris v2 ditambah 1.909 screenshot dewasa untuk gim latih) dan metadata export 29 Oktober 2026 di `export_20261029/` |
| `experiments/splits/` | Lipatan cross-validation lama dan split tetap Experiment H (`holdout_split.csv`) |

README di tiap folder menjelaskan kolom dan aturan secara rinci.

## Label

- Label gim: PEGI lebih dulu (3 dan 7 anak, 12 dan 16 remaja, 18 dewasa); ESRB hanya bila PEGI tidak ada.
- `label_v2` (opsi E): ESRB-only M menjadi dewasa, ESRB-only E10+ tidak diberi label. Label dari PEGI tidak berubah. Hasil: 2.968 gim, anak 789, remaja 1.541, dewasa 638.
- Anotasi: setiap screenshot diberi tag aspek (kekerasan, darah, gore, senjata, konten seksual, tembakau, alkohol, narkoba, horor, judi, diskriminasi, realisme manusia, bukan gameplay) lewat halaman anotasi buta, tanpa nama gim, genre, atau rating.
- `visual_age_v2`: usia visual screenshot dari tag dengan aturan codebook. Target gambar (`in_target_v2`) mensyaratkan `visual_age_v2` terisi, screenshot gameplay, dan screenshot anak hanya dari gim berlabel anak.
- Kumpulan target: 6.955 gambar (anak 3.332, remaja 3.074, dewasa 549) dari 2.107 gim.

## Filter dan Kualitas

- Gim dikeluarkan bila tidak tersedia, alias, bukan gim, tanpa rating valid, berkonten dewasa eksplisit (content descriptor Steam 3 atau 4), punya kurang dari 3 screenshot valid, atau edisi duplikat.
- Screenshot kosong (standar deviasi abu-abu di bawah 8) dan rusak dibuang. Duplikat dalam satu gim (jarak pHash paling besar 2) dibuang.
- `cv_group` adalah developer pertama yang dinormalisasi dan digabung antar-edisi. Dipakai sebagai grup pada split agar developer yang sama tidak muncul di latih dan test sekaligus.

## Screenshot

Kolom `url_thumb` dan `phash` di `images.csv` cukup untuk mengunduh ulang dan memeriksa setiap file dengan `scripts/download_screenshots.py`. File disimpan ke path di kolom `file`, relatif terhadap folder CSV, sehingga `images_v3.csv` menemukan `dataset/images/...` tanpa perubahan path. Screenshot milik developer atau publisher gim dan tidak boleh disebarkan ulang.

## Batasan

- Rating PEGI dan ESRB adalah label tingkat gim; screenshot dari gim dewasa bisa saja tidak menampilkan konten dewasa. Karena itu target gambar memakai `visual_age_v2`.
- `dataset_v2/README.md` merujuk `REPORT.md` dan folder `audit/` yang tidak ikut di repo ini.

## Lisensi

Label, anotasi, dan metadata turunan: CC BY 4.0. Metadata toko Steam dan screenshot tetap milik pemiliknya masing-masing; syarat Steam untuk metadata toko belum diperiksa.
