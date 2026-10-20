"""Indonesian report for the Experiment 1 rerun on dataset_v2, compared with the original run in results/exp1_ref/.
Every number in the prose is read from results/."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figures
from common import CLASSES, DATASET_V2, FIGURES, REPORTS, RESULTS, SEED
from docx_style import bullets, figure, heading, new_document, para, table
from evaluate import metrics
from tables import f, i, ms, pct

R, REF = RESULTS, RESULTS / "exp1_ref"
FM = figures.MODEL_LABEL
step = json.load(open(R / "step1_2.json"))
choice, choice1 = (json.load(open(p / "checkpoint_2_choice.json")) for p in (R, REF))
cv, cv1 = (pd.read_csv(p / "cv_summary.csv").set_index("model") for p in (R, REF))
ex = pd.read_csv(R / "extras_summary.csv")
tm, tm1 = (pd.read_csv(p / "test_image_metrics.csv").iloc[0] for p in (R, REF))
rb, rb1 = (pd.read_csv(p / "test_image_metrics_svm_rbf.csv").iloc[0] for p in (R, REF))
tg = pd.read_csv(R / "test_game_metrics.csv").set_index("comparison")
tg1 = pd.read_csv(REF / "test_game_metrics.csv").set_index("comparison")
tgr = pd.read_csv(R / "test_game_metrics_svm_rbf.csv").set_index("comparison")
sv = json.load(open(R / "svm_rbf_params.json"))["test_macro_f1_diff_vs_linear_svc"]
sd = pd.read_csv(R / "style_diagnostic.csv", index_col=0)
t1, t1_ref = pd.read_csv(R / "t1_counts.csv"), pd.read_csv(REF / "t1_counts.csv")
fin, fin1 = choice["final_model"], choice1["final_model"]
cnt, sz = step["counts"], step["sizes"]
games = pd.read_csv(DATASET_V2 / "games_v2.csv")
N_TAB = [0]
N_FIG = [0]


def tab(d, title, header, rows, align=None, **kw):
    N_TAB[0] += 1
    table(d, f"Tabel {N_TAB[0]}. {title}", header, rows, align=align, **kw)
    return N_TAB[0]


def fig(d, name, title, w=None):
    N_FIG[0] += 1
    figure(d, FIGURES / name, f"Gambar {N_FIG[0]}. {title}", width_cm=w)
    return N_FIG[0]


def boot_ci(pred_file, n=2000):
    """95% bootstrap interval of image-level test macro-F1, resampling test games."""
    te = pd.read_csv(pred_file)
    te = te[te["status"] == "targeted"]
    by_game = [g for _, g in te.groupby("appid")]
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        s = pd.concat([by_game[k] for k in rng.integers(0, len(by_game), len(by_game))])
        vals.append(metrics(s["target"], s["pred"])["macro_f1"])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fig_cv_compare():
    models = [m for m in cv.index if m in cv1.index]
    models = sorted(models, key=lambda m: cv.loc[m, "macro_f1_mean"])
    y = np.arange(len(models))
    fig_, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(y + 0.2, cv1.loc[models, "macro_f1_mean"], 0.38, xerr=cv1.loc[models, "macro_f1_sd"], color="#c9c8c2",
            label="Eksperimen 1 (dataset awal)", error_kw=dict(ecolor=figures.INK2, capsize=2, lw=0.8))
    ax.barh(y - 0.2, cv.loc[models, "macro_f1_mean"], 0.38, xerr=cv.loc[models, "macro_f1_sd"], color="#2a78d6",
            label="Ulang (dataset_v2)", error_kw=dict(ecolor=figures.INK2, capsize=2, lw=0.8))
    for k, m in enumerate(models):
        ax.text(cv.loc[m, "macro_f1_mean"] + cv.loc[m, "macro_f1_sd"] + 0.008, k - 0.2, f"{cv.loc[m, 'macro_f1_mean']:.3f}".replace(".", ","),
                va="center", fontsize=8, color=figures.INK2)
    ax.set_yticks(y, [FM[m] for m in models]); ax.set_xlim(0, 1)
    ax.set_xlabel("F1 makro validasi silang (rata-rata ± sd)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    figures.save(fig_, "v2_macro_f1_banding.png")


def fig_confusions():
    fig_, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, (pre, suf, title) in zip(axes, [("test_image_confusion", "", "Uji per gambar (target v2)"),
                                           ("test_game_confusion", "_model_vs_label", "Uji per gim vs label_v2")]):
        c, n = figures.read_cm(pre, suf)
        figures._cm_axes(ax, c, n, title, CLASSES)
    fig_.tight_layout()
    figures.save(fig_, "v2_confusion_uji.png")


def apr(r):
    return [f(r["accuracy"]), f(r["macro_precision"]), f(r["macro_recall"]), f(r["macro_f1"])]


APRF = ["Akurasi", "Presisi makro", "Recall makro", "F1 makro"]


def t1_compare():
    v1 = dict(zip(t1_ref["item"], t1_ref["count"]))
    v2 = dict(zip(t1["item"], t1["count"]))
    rows = [
        ["Gambar dengan target", v1["Images with a target"], v2["Images with a target"]],
        ["Target anak", v1["Target anak"], v2["Target anak"]],
        ["Target remaja", v1["Target remaja"], v2["Target remaja"]],
        ["Target dewasa", v1["Target dewasa"], v2["Target dewasa"]],
        ["Gim dengan gambar bertarget", 2185, cnt["targeted_games"]],
        ["cv_group dengan gambar bertarget", 1149, cnt["targeted_groups"]],
        ["Dikeluarkan: visual_age kosong", v1["Excluded: empty visual_age (no evidence)"], cnt["excluded_empty"]],
        ["Dikeluarkan: bukan gameplay bertag remaja atau dewasa", 0, cnt["excluded_not_gameplay"]],
        ["Dikeluarkan: anak dari gim yang labelnya bukan anak", v1["Excluded: anak from remaja or dewasa games"], cnt["excluded_anak_from_older"]],
    ]
    return ["Jumlah", "Eksperimen 1", "Ulang (v2)"], [[a, i(b), i(c)] for a, b, c in rows], ["l", "r", "r"]


def t_split():
    d = pd.read_csv(R / "t5_split_sizes.csv")
    rows = [[r["part"].replace("all targeted", "semua bertarget").replace("fold", "lipatan").replace("test", "uji"),
             i(r["images"]), i(r["games"]), i(r["n_anak"]), i(r["n_remaja"]), i(r["n_dewasa"]), pct(r["share_dewasa"])]
            for _, r in d.iterrows()]
    return ["Bagian", "Gambar", "Gim", "anak", "remaja", "dewasa", "Porsi dewasa"], rows, ["l"] + ["r"] * 6


def t_cv():
    rows = []
    for m in cv.index:
        r, r1 = cv.loc[m], cv1.loc[m]
        rows.append([FM[m], ms(r1["macro_f1_mean"], r1["macro_f1_sd"]), ms(r["macro_f1_mean"], r["macro_f1_sd"]),
                     f(r["accuracy_mean"]), f(r["macro_recall_mean"]), pct(r["severe_under_rate"])])
    return (["Model", "F1 makro Eksp. 1", "F1 makro ulang", "Akurasi ulang", "Recall makro ulang", "dewasa jadi anak"],
            rows, ["l"] + ["r"] * 5)


def t_extras():
    name = {"binary": "Biner anak vs bukan anak", "balanced_subset": "Subset seimbang"}
    rows = []
    for m in ex["model"].unique():
        rows.append([FM[m], "Semua fitur (acuan)", ms(cv.loc[m, "macro_f1_mean"], cv.loc[m, "macro_f1_sd"])])
        for fs in ["color", "texture", "edge", "global"]:
            r = ex[(ex["model"] == m) & (ex["feature_set"] == fs)].iloc[0]
            rows.append([FM[m], f"Fitur {fs} saja", ms(r["macro_f1_mean"], r["macro_f1_sd"])])
        for e in ["balanced_subset", "binary"]:
            r = ex[(ex["model"] == m) & (ex["experiment"] == e)].iloc[0]
            rows.append([FM[m], name[e], ms(r["macro_f1_mean"], r["macro_f1_sd"])])
    return ["Model", "Variasi", "F1 makro CV"], rows, ["l", "l", "r"]


def t_test_image(ci, ci1):
    rows = []
    for lab, r, c in [(f"{FM[fin1]}, Eksperimen 1", tm1, ci1), (f"{FM[fin]}, ulang (model akhir)", tm, ci),
                      ("SVC RBF, Eksperimen 1 (post hoc)", rb1, None), ("SVC RBF, ulang (post hoc)", rb, None)]:
        rows.append([lab, f(r["accuracy"]), f(r["macro_f1"]) + ("" if c is None else f" ({f(c[0])} sampai {f(c[1])})"),
                     f(r["f1_anak"]), f(r["f1_remaja"]), f(r["f1_dewasa"]),
                     f"{i(round(r['recall_dewasa'] * r['support_dewasa']))} dari {i(r['support_dewasa'])}"])
    return (["Model dan data", "Akurasi", "F1 makro (IK 95%)", "F1 anak", "F1 remaja", "F1 dewasa", "dewasa terdeteksi"],
            rows, ["l"] + ["r"] * 6)


GAME_ROWS = [
    ("model vs label", "Model vs label (semua gim berlabel)", "model vs label"),
    ("model vs label, label_visible_v2 1", "Model vs label, bukti terlihat (terhadap label_v2)", None),
    ("model vs label, label_visible_v2 0", "Model vs label, bukti tidak terlihat (terhadap label_v2)", None),
    ("model vs label, label_visible 1", "Model vs label, label_visible = 1 (kolom dataset_v2)", None),
    ("model vs label, label_visible 0", "Model vs label, label_visible = 0 (kolom dataset_v2)", None),
    ("model vs visual_age", "Model vs visual_age gim", "model vs visual_age"),
    ("annotator direct_call vs label", "Anotator (direct_call) vs label", "annotator direct_call vs label"),
    ("annotator visual_age vs label", "visual_age gim vs label", "annotator visual_age vs label"),
]


def t_game():
    rows = []
    for key, lab, key1 in GAME_ROWS:
        r = tg.loc[key]
        rows.append([lab, i(r["n"]), f(r["accuracy"]), f(r["macro_f1"]),
                     "-" if key1 is None else f(tg1.loc[key1, "macro_f1"])])
    return ["Perbandingan", "Gim", "Akurasi", "F1 makro", "F1 makro Eksp. 1"], rows, ["l", "r", "r", "r", "r"]


def t_style():
    rows = []
    for lab in sd.index:
        r = sd.loc[lab]
        rows.append([lab, i(r["n"])] + [pct(r[c]) for c in CLASSES])
    return ["Label gim asal", "Gambar", "Prediksi anak", "Prediksi remaja", "Prediksi dewasa"], rows, ["l"] + ["r"] * 4


def like_for_like():
    """Both final models scored on both test targets; paired game bootstrap of v2 minus Experiment 1 on the Experiment 1 target."""
    v1 = pd.read_csv(REF / "test_all_images_predictions.csv")
    v2 = pd.read_csv(R / "test_all_images_predictions.csv")
    a = v1[v1["status"] == "targeted"][["image_id", "appid", "target", "pred"]].merge(
        v2[["image_id", "pred"]].rename(columns={"pred": "pred2"}), on="image_id")
    b = v2[v2["status"] == "targeted"][["image_id", "target", "pred"]].merge(
        v1[["image_id", "pred"]].rename(columns={"pred": "pred1"}), on="image_id")
    b = b.merge(v2[["image_id", "appid"]], on="image_id")

    def paired_ci(df, new, old):
        by_game = [g for _, g in df.groupby("appid")]
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(2000):
            s = pd.concat([by_game[k] for k in rng.integers(0, len(by_game), len(by_game))])
            diffs.append(metrics(s["target"], s[new])["macro_f1"] - metrics(s["target"], s[old])["macro_f1"])
        return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    out = {"t1_m1": metrics(a["target"], a["pred"]), "t1_m2": metrics(a["target"], a["pred2"]),
           "t2_m1": metrics(b["target"], b["pred1"]), "t2_m2": metrics(b["target"], b["pred"]),
           "ci": paired_ci(a, "pred2", "pred"), "ci2": paired_ci(b, "pred", "pred1"), "n1": len(a), "n2": len(b)}
    json.dump({k: (v if not isinstance(v, dict) else {kk: float(vv) for kk, vv in v.items()}) for k, v in out.items()},
              open(R / "like_for_like.json", "w"), indent=1)
    return out


def t_lfl(L):
    rows = []
    for tgt, n, k1, k2 in [("Target Eksperimen 1", L["n1"], "t1_m1", "t1_m2"), ("Target v2", L["n2"], "t2_m1", "t2_m2")]:
        for lab, k in [(f"Model Eksperimen 1 ({FM[fin1]})", k1), (f"Model ulang ({FM[fin]})", k2)]:
            m = L[k]
            rows.append([tgt, lab, i(n), f(m["macro_f1"]), f(m["f1_dewasa"]),
                         f"{i(round(m['recall_dewasa'] * m['support_dewasa']))} dari {i(m['support_dewasa'])}"])
    return ["Target uji", "Model", "Gambar", "F1 makro", "F1 dewasa", "dewasa terdeteksi"], rows, ["l", "l", "r", "r", "r", "r"]


def build():
    ci = boot_ci(R / "test_all_images_predictions.csv")
    ci1 = boot_ci(REF / "test_all_images_predictions.csv")
    L = like_for_like()
    fig_cv_compare()
    fig_confusions()
    lf, lf1 = cv.loc[fin], cv1.loc[fin1]
    ml, ml1 = tg.loc["model vs label"], tg1.loc["model vs label"]
    vis, novis = tg.loc["model vs label, label_visible_v2 1"], tg.loc["model vs label, label_visible_v2 0"]
    av, ad = tg.loc["annotator visual_age vs label"], tg.loc["annotator direct_call vs label"]
    n_dw = int(round(tm["recall_dewasa"] * tm["support_dewasa"]))
    n_dw1 = int(round(tm1["recall_dewasa"] * tm1["support_dewasa"]))
    gp = pd.read_csv(R / "test_game_predictions.csv")
    n_game_dw = int((gp["pred"] == "dewasa").sum())
    n_label_dw = int((gp["label"] == "dewasa").sum())
    gains = (cv.drop(["dummy_most_frequent", "dummy_stratified"])["macro_f1_mean"]
             - cv1.drop(["dummy_most_frequent", "dummy_stratified"])["macro_f1_mean"])
    agg = choice["aggregation"]

    d = new_document()
    p = d.add_paragraph(); p.alignment = 1
    p.add_run("LAPORAN EKSPERIMEN 1 ULANG (DATASET V2)").bold = True
    p = d.add_paragraph(); p.alignment = 1
    p.add_run("Klasifikasi Konten Usia per Tangkapan Layar Gim Steam dengan Fitur Filter Manual dan Model Klasik").bold = True

    heading(d, "1. Ringkasan")
    bullets(d, [
        f"Eksperimen 1 dijalankan ulang dengan metode, fitur, model, grid, seed dan split uji yang sama; yang berubah hanya data, yaitu dataset_v2 (label_v2, visual_age_v2, in_target_v2).",
        f"F1 makro validasi silang naik untuk semua model nondummy, sebesar {f(gains.min())} sampai {f(gains.max())}. Model akhir tetap {FM[fin]} ({ms(lf['macro_f1_mean'], lf['macro_f1_sd'])}; sebelumnya {ms(lf1['macro_f1_mean'], lf1['macro_f1_sd'])}).",
        f"Uji per gambar: F1 makro {f(tm['macro_f1'])} (IK 95% {f(ci[0])} sampai {f(ci[1])}) dibanding {f(tm1['macro_f1'])} pada Eksperimen 1; gambar dewasa yang terdeteksi {n_dw} dari {i(tm['support_dewasa'])} (sebelumnya {n_dw1} dari {i(tm1['support_dewasa'])}).",
        f"Kenaikan per gambar ({f(tm['macro_f1'] - tm1['macro_f1'])}) terdiri atas efek target dan efek data latih. Model Eksperimen 1 yang dinilai pada target v2 hanya naik {f(L['t2_m1']['macro_f1'] - L['t1_m1']['macro_f1'])}; pada target v2 yang sama, model yang dilatih ulang lebih tinggi {f(L['t2_m2']['macro_f1'] - L['t2_m1']['macro_f1'])} (IK 95% selisih {f(L['ci2'][0])} sampai {f(L['ci2'][1])}). Pada target Eksperimen 1, model ulang hanya {f(L['t1_m2']['macro_f1'] - L['t1_m1']['macro_f1'])} lebih tinggi (IK 95% {f(L['ci'][0])} sampai {f(L['ci'][1])}, mencakup nol).",
        f"Uji per gim terhadap label_v2: akurasi {pct(ml['accuracy'])}, F1 makro {f(ml['macro_f1'])} (Eksperimen 1 terhadap label lama: {pct(ml1['accuracy'])}, {f(ml1['macro_f1'])}). Model tidak memprediksi dewasa untuk satu gim pun ({n_game_dw} dari {n_label_dw} gim dewasa).",
        "Set uji ini sudah dibuka untuk kedua kalinya pada Eksperimen 1 (LinearSVC dan SVC RBF), jadi ini pembukaan ketiga. Angka uji di laporan ini bukan perkiraan yang bersih untuk data baru.",
    ])

    heading(d, "2. Perubahan Data")
    para(d, "Ekspor dan tag anotasi tidak berubah. dataset_v2 mengubah tiga aturan (rinciannya di dataset_v2/README.md): "
            "label_v2 memetakan ESRB M tanpa PEGI ke dewasa dan mengosongkan label ESRB E10+ tanpa PEGI; "
            "aturan R1 menghitung gambling = simulated sebagai remaja, bukan dewasa; aturan W1 menghitung tangkapan layar dengan blood = realistic dan horror = strong sebagai dewasa. "
            "Selain itu, gambar bukan gameplay yang bertag remaja atau dewasa kini dikeluarkan dari target. Gambar anak tetap hanya diambil dari gim yang labelnya anak, sekarang menurut label_v2.")
    tab(d, "Target per gambar, Eksperimen 1 dan ulang", *t1_compare())
    para(d, f"Split uji dipakai ulang tanpa perubahan: {i(sz['test_games'])} gim uji dan {i(sz['train_games'])} gim latih, dipisah per cv_group. "
            f"Dengan target v2, set uji per gambar berisi {i(sz['test_images_targeted'])} gambar ({step['split']['n_dewasa_test']} dewasa) dan selisih porsi kelasnya terhadap seluruh target {f(step['split']['max_share_gap_pp'], 2)} poin persentase. "
            "Lipatan pengembangan dibuat ulang dengan prosedur dan seed yang sama karena targetnya berubah.")
    tab(d, "Ukuran lipatan dan set uji (target v2)", *t_split())

    heading(d, "3. Hasil Validasi Silang")
    para(d, "Validasi silang bersarang (5 lipatan luar, 3 lipatan dalam, keduanya per cv_group) dengan grid yang sama seperti Eksperimen 1. "
            f"Kolom terakhir adalah porsi gambar dewasa yang diprediksi anak. Kedua model teratas untuk percobaan tambahan adalah {', '.join(FM[m] for m in json.load(open(R / 'top2_models.json')))}.")
    tab(d, "F1 makro validasi silang per model", *t_cv())
    fig(d, "v2_macro_f1_banding.png", "F1 makro validasi silang, Eksperimen 1 dan ulang", w=13)
    tab(d, "Percobaan tambahan pada dua model teratas (target v2)", *t_extras())
    para(d, f"Model akhir dipilih dengan aturan yang sama: model nondummy paling sederhana dalam satu simpangan baku dari rata-rata terbaik. "
            f"{FM[fin]} kini juga yang terbaik secara rata-rata. Aturan agregasi per gim yang terpilih pada gim latih di luar lipatan adalah k = {int(agg['k'])}, t = {f(agg['t'], 2)} "
            f"(Eksperimen 1: k = {int(choice1['aggregation']['k'])}, t = {f(choice1['aggregation']['t'], 2)}). Pilihan ini ditulis di reports/checkpoint_2.md sebelum hasil uji dihitung.")

    heading(d, "4. Hasil Uji per Gambar")
    tab(d, "Uji per gambar, Eksperimen 1 dan ulang", *t_test_image(ci, ci1))
    para(d, f"SVC RBF diuji post hoc dengan prosedur yang sama dan tetap bukan model akhir; selisih F1 makronya terhadap {FM[fin]} adalah {f(sv['diff'])} "
            f"(IK 95% bootstrap per gim {f(sv['ci_low'])} sampai {f(sv['ci_high'])}).")
    fig(d, "v2_confusion_uji.png", "Matriks kebingungan model akhir pada set uji (jumlah dan persentase per baris)", w=15)
    para(d, "Target v2 berbeda dari target Eksperimen 1 menurut definisinya: R1 mengeluarkan gambar judi simulasi dari kelas dewasa (pada Eksperimen 1 sebagian besar gambar ini diprediksi anak di luar lipatan), "
            "W1 menambahkan gambar dengan darah realistis dan horor kuat, dan gambar bukan gameplay dikeluarkan. "
            "Karena itu skor kedua target tidak bisa dibandingkan langsung. Tabel berikut menilai kedua model akhir pada kedua target agar efek data latih terpisah dari efek target.")
    n_lfl = tab(d, "Kedua model akhir pada kedua target uji", *t_lfl(L))
    para(d, f"Mengganti target saja hampir tidak mengubah skor model Eksperimen 1 ({f(L['t1_m1']['macro_f1'])} menjadi {f(L['t2_m1']['macro_f1'])}). "
            f"Melatih ulang dengan dataset_v2 menaikkan F1 makro {f(L['t2_m2']['macro_f1'] - L['t2_m1']['macro_f1'])} pada target v2 (IK 95% bootstrap berpasangan per gim {f(L['ci2'][0])} sampai {f(L['ci2'][1])}) "
            f"dan {f(L['t1_m2']['macro_f1'] - L['t1_m1']['macro_f1'])} pada target Eksperimen 1 (IK 95% {f(L['ci'][0])} sampai {f(L['ci'][1])}, mencakup nol). "
            "Jadi data latih v2 membantu terutama bila diuji dengan definisi target yang sama dengan pelatihannya.")

    heading(d, "5. Hasil Uji per Gim")
    para(d, f"Setiap gim uji diberi prediksi dari kelima tangkapan layarnya dengan aturan k = {int(agg['k'])}, t = {f(agg['t'], 2)}, lalu dibandingkan dengan label_v2. "
            f"Gim tanpa label_v2 ({i(tg.loc['model vs visual_age', 'n'] - ml['n'])} gim uji) tidak dinilai. "
            "Strata bukti terlihat berarti visual_age gim (usia tertua dari tangkapan layarnya) minimal setua labelnya. "
            "Kolom label_visible di dataset_v2 dihitung terhadap label ekspor lama, sehingga strata juga dihitung ulang terhadap label_v2; keduanya ditampilkan.")
    tab(d, "Uji per gim", *t_game())
    para(d, f"Model cocok dengan label_v2 pada {pct(vis['accuracy'])} gim yang buktinya terlihat dan {pct(novis['accuracy'])} gim yang buktinya tidak terlihat. "
            f"Sebagai acuan, visual_age gim yang diturunkan dari tag anotator mencapai F1 makro {f(av['macro_f1'])} terhadap label_v2. "
            f"Model tidak memprediksi dewasa untuk gim mana pun karena aturan agregasi membutuhkan dua tangkapan layar dengan peluang dewasa di atas {f(agg['t'], 2)}; hal yang sama terjadi pada Eksperimen 1.")

    heading(d, "6. Diagnostik Gaya")
    para(d, "Gambar anak dari gim yang labelnya bukan anak tidak masuk target. Model akhir memprediksinya sebagai berikut, menurut label gim asal.")
    tab(d, "Prediksi model akhir pada gambar anak yang dikeluarkan", *t_style())

    heading(d, "7. Catatan Keabsahan")
    bullets(d, [
        "Set uji dibuka untuk ketiga kalinya. Keputusan berikutnya sebaiknya diambil dari validasi silang; set uji baru (gim yang belum pernah dipakai) diperlukan untuk angka akhir.",
        "Target dewasa v2 belum melalui anotasi ulang yang ketat. Pemeriksaan acak pada dataset_v2 menemukan banyak tag gore dan gross yang meragukan, jadi label dewasa per gambar masih berisik.",
        f"Skor uji dari dua definisi target tidak setara. Untuk membandingkan model atau data latih, pakai baris dengan target yang sama (Tabel {n_lfl}).",
        "Semua hiperparameter, aturan pemilihan model dan aturan agregasi dipilih dari data latih saja, sebelum set uji dibuka dalam pengulangan ini.",
    ])
    out = REPORTS / "laporan_eksperimen_1_v2.docx"
    d.save(out)
    print("saved", out)


if __name__ == "__main__":
    build()
