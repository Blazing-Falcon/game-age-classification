"""Handcrafted filter features from pixels only."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor_kernel

from common import DATASET_V3, FEATURES, ROOT

cv2.setNumThreads(1)
GABOR_THETAS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GABOR_FREQS = [0.1, 0.2, 0.3]
GABOR_KERNELS = [(np.real(k).astype(np.float32), np.imag(k).astype(np.float32))
                 for f in GABOR_FREQS for th in GABOR_THETAS
                 for k in [gabor_kernel(f, theta=th)]]
GABOR_NAMES = [f"f{f}_t{int(round(th / np.pi * 180))}" for f in GABOR_FREQS for th in GABOR_THETAS]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def _names():
    n = {"color": [], "texture": [], "edge": [], "global": []}
    n["color"] += [f"hsv_h{i}" for i in range(16)] + [f"hsv_s{i}" for i in range(8)] + [f"hsv_v{i}" for i in range(8)]
    for ch in "rgb":
        n["color"] += [f"{ch}_mean", f"{ch}_std", f"{ch}_skew"]
    n["color"] += ["colorfulness", "dark_ratio", "bright_ratio", "red_ratio"]
    n["texture"] += [f"lbp{i}" for i in range(10)] + [f"glcm_{p}" for p in GLCM_PROPS]
    for g in GABOR_NAMES:
        n["texture"] += [f"gabor_{g}_mean", f"gabor_{g}_std"]
    n["edge"] += ["canny_density", "sobel_mean", "sobel_std"]
    n["edge"] += [f"hog{i}" for i in range(3276)]
    n["global"] += ["gray_mean", "gray_std", "gray_entropy"]
    return n


NAMES = _names()


def extract(path):
    return extract_bgr(cv2.imread(str(path), cv2.IMREAD_COLOR))


def extract_bgr(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f = {}

    # color
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL)  # all channels 0-255
    for name, ch, bins in [("h", 0, 16), ("s", 1, 8), ("v", 2, 8)]:
        h = np.bincount(((hsv[..., ch].astype(np.int32) * bins) // 256).ravel(), minlength=bins).astype(np.float64)
        h /= h.sum()
        for i in range(bins):
            f[f"hsv_{name}{i}"] = h[i]
    rgbf = rgb.reshape(-1, 3).astype(np.float64)
    for i, ch in enumerate("rgb"):
        x = rgbf[:, i]
        f[f"{ch}_mean"] = x.mean()
        f[f"{ch}_std"] = x.std()
        f[f"{ch}_skew"] = float(skew(x)) if x.std() > 0 else 0.0
    rg = rgbf[:, 0] - rgbf[:, 1]
    yb = 0.5 * (rgbf[:, 0] + rgbf[:, 1]) - rgbf[:, 2]
    f["colorfulness"] = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    v = hsv[..., 2].astype(np.float64) / 255
    f["dark_ratio"] = (v < 0.2).mean()
    f["bright_ratio"] = (v > 0.8).mean()
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    f["red_ratio"] = ((r > 100) & (r > 1.5 * g) & (r > 1.5 * b)).mean()

    # texture
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    h = np.bincount(lbp.astype(np.int32).ravel(), minlength=10).astype(np.float64)
    h /= h.sum()
    for i in range(10):
        f[f"lbp{i}"] = h[i]
    q = (gray // 4).astype(np.uint8)  # 64 gray levels
    glcm = graycomatrix(q, [1, 2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                        symmetric=True, normed=True)
    for p in GLCM_PROPS:
        f[f"glcm_{p}"] = graycoprops(glcm, p).mean()
    g32 = gray.astype(np.float32)
    for name, (kr, ki) in zip(GABOR_NAMES, GABOR_KERNELS):
        mag = np.hypot(cv2.filter2D(g32, cv2.CV_32F, kr), cv2.filter2D(g32, cv2.CV_32F, ki))
        f[f"gabor_{name}_mean"] = float(mag.mean())
        f[f"gabor_{name}_std"] = float(mag.std())

    # edge
    f["canny_density"] = (cv2.Canny(gray, 100, 200) > 0).mean()
    sx = cv2.Sobel(g32, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(g32, cv2.CV_32F, 0, 1)
    mag = np.hypot(sx, sy)
    f["sobel_mean"] = float(mag.mean())
    f["sobel_std"] = float(mag.std())
    small = cv2.resize(gray, (224, 128), interpolation=cv2.INTER_AREA)
    hv = hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
             block_norm="L2-Hys", feature_vector=True)
    for i, x in enumerate(hv):
        f[f"hog{i}"] = x

    # global
    f["gray_mean"] = gray.mean()
    f["gray_std"] = gray.std()
    p = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = p[p > 0] / p.sum()
    f["gray_entropy"] = float(-(p * np.log2(p)).sum())
    return np.array([f[c] for g in NAMES.values() for c in g], dtype=np.float32)


COLUMNS = [c for g in NAMES.values() for c in g]


def _work(path):
    return extract(path)


def run(workers=4):
    images = pd.read_csv(DATASET_V3 / "images_v3.csv")
    paths = [ROOT / p for p in images["file"]]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_work, paths, chunksize=64))
    df = pd.DataFrame(np.vstack(rows), columns=COLUMNS)
    df.insert(0, "image_id", images["image_id"].values)
    FEATURES.mkdir(exist_ok=True)
    df.to_parquet(FEATURES / "handcrafted.parquet", index=False)
    groups = {c: g for g, cols in NAMES.items() for c in cols}
    json.dump(groups, open(FEATURES / "feature_groups.json", "w"), indent=1)
    write_checks(df)
    return df


def write_checks(df):
    X = df[COLUMNS].to_numpy(np.float64)
    checks = {"n_rows": len(df), "n_features": len(COLUMNS),
              "nan_columns": [c for c, v in zip(COLUMNS, np.isnan(X).any(axis=0)) if v],
              "constant_columns": [c for c, v in zip(COLUMNS, np.nanstd(X, axis=0) == 0) if v],
              "inf_values": int(np.isinf(X).sum())}
    json.dump(checks, open(FEATURES.parent / "results" / "feature_checks.json", "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        import time
        images = pd.read_csv(DATASET_V3 / "images_v3.csv").head(20)
        t0 = time.time()
        for p in images["file"]:
            x = extract(ROOT / p)
        print((time.time() - t0) / 20, "s/img", x.shape, len(COLUMNS), {g: len(c) for g, c in NAMES.items()})
        print(np.isnan(x).sum())
    else:
        df = run()
        print(df.shape)
