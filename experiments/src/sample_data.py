"""Example rows before and after feature extraction, for the three images shown in Figure 1.

Writes results/contoh_data/: sebelum.csv (what the pipeline starts from), sesudah.csv (all 3,367 features)
and kamus_kolom.csv (one line per column family). Aspect tags and the game label are left out of
sebelum.csv because they only define the target and are never features.
"""
import json
import re

import pandas as pd

from common import CLASSES, DATASET, DATASET_V3, FEATURES, RESULTS

OUT = RESULTS / "contoh_data"

KAMUS = [
    ("hsv_h0 .. hsv_h15", r"hsv_h\d+", "color", "Proporsi piksel pada 16 bin hue (HSV)"),
    ("hsv_s0 .. hsv_s7", r"hsv_s\d+", "color", "Proporsi piksel pada 8 bin saturasi"),
    ("hsv_v0 .. hsv_v7", r"hsv_v\d+", "color", "Proporsi piksel pada 8 bin value (kecerahan)"),
    ("{r,g,b}_{mean,std,skew}", r"[rgb]_(mean|std|skew)", "color", "Rata-rata, simpangan baku dan skewness tiap kanal RGB (0-255)"),
    ("colorfulness", r"colorfulness", "color", "Colorfulness Hasler dan Süsstrunk"),
    ("dark_ratio, bright_ratio", r"(dark|bright)_ratio", "color", "Proporsi piksel dengan V < 0,2 dan V > 0,8"),
    ("red_ratio", r"red_ratio", "color", "Proporsi piksel dominan merah (R > 100, R > 1,5 G, R > 1,5 B)"),
    ("lbp0 .. lbp9", r"lbp\d+", "texture", "Histogram LBP uniform (P = 8, R = 1), dinormalisasi"),
    ("glcm_{contrast, dissimilarity, homogeneity, energy, correlation, ASM}", r"glcm_\w+", "texture",
     "Sifat GLCM, rata-rata atas jarak 1 dan 2 dan empat sudut (abu-abu 64 level)"),
    ("gabor_f{0.1,0.2,0.3}_t{0,45,90,135}_{mean,std}", r"gabor_.+", "texture", "Rata-rata dan simpangan baku magnitudo filter Gabor"),
    ("canny_density", r"canny_density", "edge", "Proporsi piksel tepi Canny (ambang 100 dan 200)"),
    ("sobel_mean, sobel_std", r"sobel_(mean|std)", "edge", "Rata-rata dan simpangan baku magnitudo gradien Sobel"),
    ("hog0 .. hog3275", r"hog\d+", "edge", "HOG pada citra abu-abu 128 x 224 (9 orientasi, sel 16 x 16, blok 2 x 2, L2-Hys)"),
    ("gray_mean, gray_std, gray_entropy", r"gray_(mean|std|entropy)", "global", "Kecerahan rata-rata, kontras dan entropi Shannon citra abu-abu"),
]


def examples():
    ex = json.load(open(RESULTS / "filter_examples.json"))
    return [ex[c]["image_id"] for c in CLASSES]


def main():
    ids = examples()
    table = pd.read_csv(RESULTS / "image_table.csv").set_index("image_id")
    images = pd.concat([pd.read_csv(DATASET / "images.csv"), pd.read_csv(DATASET_V3 / "export_20261029" / "images.csv")])
    images = images.drop_duplicates("image_id").set_index("image_id")
    before = table.loc[ids, ["appid", "cv_group", "file", "target"]].join(images[["width", "height"]])
    before = before[["appid", "cv_group", "file", "width", "height", "target"]].reset_index()
    feats = pd.read_parquet(FEATURES / "handcrafted.parquet").set_index("image_id").loc[ids]
    after = feats.reset_index()
    after.insert(1, "target", before["target"].values)

    groups = json.load(open(FEATURES / "feature_groups.json"))
    kamus = pd.DataFrame(KAMUS, columns=["kolom", "pola", "kelompok", "keterangan"])
    kamus["jumlah"] = [sum(1 for c, g in groups.items() if g == grp and re.fullmatch(pat, c)) for pat, grp in zip(kamus["pola"], kamus["kelompok"])]
    assert kamus["jumlah"].sum() == len(groups) == feats.shape[1]

    OUT.mkdir(exist_ok=True)
    before.to_csv(OUT / "sebelum.csv", index=False)
    after.to_csv(OUT / "sesudah.csv", index=False)
    kamus[["kolom", "kelompok", "jumlah", "keterangan"]].to_csv(OUT / "kamus_kolom.csv", index=False)
    print(before.shape, after.shape, kamus["jumlah"].sum())


if __name__ == "__main__":
    main()
