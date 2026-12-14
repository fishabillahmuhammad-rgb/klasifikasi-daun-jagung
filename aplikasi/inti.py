"""Inti aplikasi: citra -> fitur -> SVM -> keparahan -> CF. Dipisah dari tampilan agar bisa diuji."""
import os, tempfile
import joblib
import cv2
import numpy as np
import pandas as pd
import extract_features as ef
import cf_engine as cf

_DIR = os.path.dirname(os.path.abspath(__file__))
FITUR = ["mean_R", "mean_G", "mean_B", "std_R", "std_G", "std_B", "mean_H", "mean_S", "mean_V", "persen_lesi",
         "rasio_hijau", "jumlah_bercak", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
NAMA_KELAS = {"Karat": "Karat daun", "Bercak": "Bercak daun abu-abu", "Sehat": "Sehat"}
_model = None


def model():
    global _model
    if _model is None:
        _model = joblib.load(os.path.join(_DIR, "model_svm.joblib"))
    return _model


def analisis(path_citra, kelembapan_tinggi=False):
    """Mengembalikan dict hasil; None bila citra tidak bisa dibaca. Citra tidak disimpan."""
    f, overlay = ef.extract(path_citra)
    if f is None:
        return None
    # batas daun yang dipakai segmentasi (kuning) dan porsinya terhadap bingkai
    img = cv2.resize(cv2.imread(path_citra), (256, 256), interpolation=cv2.INTER_AREA)
    mask = ef.leaf_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = overlay.copy()
    cv2.drawContours(overlay, cnts, -1, (255, 220, 0), 1)
    x = pd.DataFrame([[f[k] for k in FITUR]], columns=FITUR)
    m = model()
    proba = dict(zip(m.classes_, m.predict_proba(x)[0]))
    pred = max(proba, key=proba.get)
    hasil = cf.penalaran(proba, f["persen_lesi"], cf_lembap=cf.CF_LEMBAP_TINGGI if kelembapan_tinggi else 0.0)
    return {"fitur": f, "overlay": overlay, "proba": proba, "prediksi": pred, "persen_lesi": f["persen_lesi"], "porsi_daun": float(mask.mean()), "cf": hasil}


def analisis_bytes(data, suffix=".jpg", kelembapan_tinggi=False):
    """Untuk unggahan: tulis ke berkas sementara, analisis, lalu hapus (foto tidak disimpan)."""
    fd, p = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return analisis(p, kelembapan_tinggi)
    finally:
        try: os.remove(p)
        except OSError: pass
