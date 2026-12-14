"""
extract_features.py
Mengubah folder foto daun jagung menjadi tabel fitur numerik (1 baris = 1 foto)
untuk diolah di Excel (template: Olah_Data_Fitur_Jagung.xlsx) dan dilatih di Python.

Struktur folder masukan (nama subfolder menentukan kelas, huruf besar/kecil bebas):
    data/
      Common_Rust/ ...jpg      -> Karat
      Gray_Leaf_Spot/ ...jpg   -> Bercak   (juga: Cercospora_leaf_spot)
      Healthy/ ...jpg          -> Sehat
      Blight/ ...jpg           -> dilewati (di luar judul)

Contoh di Google Colab:
    !pip install -q opencv-python-headless scikit-image scikit-learn pandas openpyxl
    !python extract_features.py --input /content/data --output hasil_fitur \
        --sumber PlantVillage --max-per-class 800

Keluaran: hasil_fitur.xlsx dan hasil_fitur.csv. Tempel isi XLSX (bukan CSV) ke sheet
Data di Excel agar angka desimal tidak terbaca sebagai teks pada Excel berbahasa Indonesia.

CATATAN METODE
- Segmentasi lesi memakai ambang warna HSV sederhana (baseline). Hasilnya perlu
  diperiksa visual pada beberapa foto (lihat --debug) dan ambangnya boleh disetel.
- Pembagian Latih/Validasi/Uji dilakukan stratified dengan seed tetap. PlantVillage
  memuat banyak foto dari daun yang sama, sehingga foto yang mirip bisa jatuh di data
  latih dan uji sekaligus. Akurasi yang tinggi bisa terlalu optimistis; tulis ini di
  bagian keterbatasan paper.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import StratifiedKFold, train_test_split

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# --- Ambang segmentasi (skala OpenCV: H 0-179, S dan V 0-255). Boleh disetel. ---
GREEN_H_MIN, GREEN_H_MAX = 35, 85      # rentang hijau
GREEN_S_MIN, GREEN_V_MIN = 40, 40      # hijau harus cukup jenuh dan terang
MIN_V_DAUN = 30                         # piksel lebih gelap dari ini dianggap latar hitam
EDGE_ERODE = 4                          # lebar tepi daun yang dibuang (piksel, gambar 256x256)
MIN_BERCAK_PX = 20                      # bercak lebih kecil dari ini dianggap noise (pada gambar 256x256)

FEATURES = [
    "mean_R", "mean_G", "mean_B", "std_R", "std_G", "std_B",
    "mean_H", "mean_S", "mean_V",
    "persen_lesi", "rasio_hijau", "jumlah_bercak",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
]


def folder_to_class(name):
    n = name.lower()
    if "healthy" in n or "sehat" in n:
        return "Sehat"
    if "rust" in n or "karat" in n:
        return "Karat"
    if "gray" in n or "grey" in n or "cercospora" in n or "bercak" in n:
        return "Bercak"
    return None  # kelas lain (mis. blight) dilewati


def leaf_mask(hsv):
    """Mask daun: piksel jenuh (daun) dipisah dari latar (abu/putih/hitam) dengan Otsu pada saluran S."""
    s, v = hsv[..., 1], hsv[..., 2]
    thr, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((s > thr) & (v > MIN_V_DAUN)).astype(np.uint8)  # latar hitam (V rendah) ikut dibuang
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        cv2.drawContours(filled, [big], -1, 1, thickness=cv2.FILLED)  # menutup lubang (lesi pucat)
    # kikis tepi: piksel pinggir daun bercampur dengan latar dan terbaca seperti lesi palsu
    eroded = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_ERODE + 1,) * 2))
    if eroded.sum() >= 0.05 * eroded.size:
        filled = eroded
    if filled.sum() < 0.05 * filled.size:  # gagal: pakai seluruh gambar
        filled[:] = 1
    return filled.astype(bool)


def extract(path):
    img = cv2.imread(path)
    if img is None:
        return None, None
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = leaf_mask(hsv)
    n_leaf = int(mask.sum())

    # --- fitur warna (hanya piksel daun) ---
    px = rgb[mask].astype(float)
    hp = hsv[mask].astype(float)
    f = {
        "mean_R": px[:, 0].mean(), "mean_G": px[:, 1].mean(), "mean_B": px[:, 2].mean(),
        "std_R": px[:, 0].std(), "std_G": px[:, 1].std(), "std_B": px[:, 2].std(),
        "mean_H": hp[:, 0].mean() * 2.0,         # derajat 0-360
        "mean_S": hp[:, 1].mean() / 255.0,       # 0-1
        "mean_V": hp[:, 2].mean() / 255.0,       # 0-1
    }

    # --- lesi: piksel daun yang BUKAN hijau sehat ---
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= GREEN_H_MIN) & (h <= GREEN_H_MAX) & (s >= GREEN_S_MIN) & (v >= GREEN_V_MIN) & mask
    lesion = (mask & ~green).astype(np.uint8)
    lesion = cv2.morphologyEx(lesion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_les = int(lesion.sum())
    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(lesion, connectivity=8)
    n_bercak = int(sum(1 for i in range(1, n_comp) if stats[i, cv2.CC_STAT_AREA] >= MIN_BERCAK_PX))
    f["persen_lesi"] = n_les / n_leaf
    f["rasio_hijau"] = int(green.sum()) / n_leaf
    f["jumlah_bercak"] = n_bercak

    # --- tekstur GLCM pada kotak pembatas daun ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray[~mask] = 0
    ys, xs = np.where(mask)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    q = (crop // 8).astype(np.uint8)  # 32 level keabuan
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for name in ("contrast", "homogeneity", "energy", "correlation"):
        f["glcm_" + name] = float(graycoprops(glcm, name).mean())

    overlay = rgb.copy()
    overlay[lesion.astype(bool)] = (255, 0, 0)
    return f, overlay


def collect(root, max_per_class, seed):
    rng = np.random.default_rng(seed)
    per_class = {"Karat": [], "Bercak": [], "Sehat": []}
    for dirpath, _, files in os.walk(root):
        cls = folder_to_class(os.path.basename(dirpath))
        if cls is None:
            continue
        for fn in files:
            if fn.lower().endswith(IMG_EXT):
                per_class[cls].append(os.path.join(dirpath, fn))
    out = []
    for cls, paths in per_class.items():
        paths = sorted(paths)
        if max_per_class and len(paths) > max_per_class:
            idx = rng.choice(len(paths), size=max_per_class, replace=False)
            paths = [paths[i] for i in sorted(idx)]
        out += [(p, cls) for p in paths]
    return out, {k: len(v) for k, v in per_class.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder induk berisi subfolder kelas")
    ap.add_argument("--output", default="hasil_fitur", help="nama dasar berkas keluaran")
    ap.add_argument("--sumber", default="PlantVillage", help="label sumber dataset")
    ap.add_argument("--max-per-class", type=int, default=0, help="batasi jumlah foto per kelas (0 = semua)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--debug", type=int, default=0, help="simpan N gambar overlay lesi ke folder debug_lesi")
    a = ap.parse_args()

    items, found = collect(a.input, a.max_per_class, a.seed)
    print("Foto ditemukan per kelas:", found, "| diproses:", len(items))
    if not items:
        sys.exit("Tidak ada foto. Periksa nama subfolder (rust/gray/healthy).")

    rows, saved = [], 0
    if a.debug:
        os.makedirs("debug_lesi", exist_ok=True)
    for i, (p, cls) in enumerate(items, 1):
        try:
            f, ov = extract(p)
        except Exception as e:  # satu foto rusak tidak boleh menghentikan semuanya
            print("Lewati", p, e)
            continue
        if f is None:
            continue
        rows.append({"nama_file": os.path.basename(p), "sumber": a.sumber, "kelas": cls, **f})
        if a.debug and saved < a.debug:
            cv2.imwrite(os.path.join("debug_lesi", f"{cls}_{os.path.basename(p)}.png"),
                        cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            saved += 1
        if i % 200 == 0:
            print(f"  {i}/{len(items)}")

    df = pd.DataFrame(rows)

    # --- pembagian stratified 70/15/15 + fold 1-5 pada data latih ---
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=df["kelas"], random_state=a.seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=df.loc[tmp, "kelas"], random_state=a.seed)
    df["split"] = ""
    df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "Latih", "Validasi", "Uji"
    df["fold"] = np.nan
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=a.seed)
    sub = df.loc[tr]
    for k, (_, vi) in enumerate(skf.split(sub, sub["kelas"]), 1):
        df.loc[sub.index[vi], "fold"] = k

    cols = ["nama_file", "sumber", "kelas", "split", "fold"] + FEATURES
    df = df[cols]
    for c in FEATURES:
        df[c] = df[c].round(4)
    df.to_csv(a.output + ".csv", index=False)
    df.to_excel(a.output + ".xlsx", index=False)
    print(df.groupby(["kelas", "split"]).size().unstack(fill_value=0))
    print("Selesai ->", a.output + ".xlsx")


if __name__ == "__main__":
    main()
