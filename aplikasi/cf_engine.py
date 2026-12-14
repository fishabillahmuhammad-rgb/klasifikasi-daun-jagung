"""Mesin penalaran Certainty Factor (forward chaining) untuk rekomendasi pengendalian.

Aturan, nilai MB/MD, dan batas keparahan sama dengan yang dipakai di paper.
NILAI MB/MD ADALAH ESTIMASI AWAL PENULIS dan belum divalidasi pakar penyakit tanaman.
"""
BATAS_RINGAN = BATAS_SEDANG = None
_b = open(__file__.replace("cf_engine.py", "batas.txt")).read().split()
BATAS_RINGAN, BATAS_SEDANG = float(_b[0]), float(_b[1])   # tersil persen_lesi pada data latih yang sakit
CF_KEPARAHAN = 0.85    # asumsi: segmentasi warna hanya perkiraan
CF_LEMBAP_TINGGI = 0.7 # dipakai bila pengguna memilih "kelembapan tinggi" (tidak dipakai dalam percobaan paper)

# (id, penyakit, keparahan, faktor, MB, MD, konklusi); CF pakar = MB - MD
ATURAN = [
    ("R1", "Karat", "Ringan", "-", 0.70, 0.10, "K1"),
    ("R2", "Karat", "Sedang", "-", 0.80, 0.10, "K2"),
    ("R3", "Karat", "Berat", "-", 0.90, 0.10, "K3"),
    ("R4", "Bercak", "Ringan", "-", 0.70, 0.10, "K1"),
    ("R5", "Bercak", "Sedang", "-", 0.80, 0.10, "K2"),
    ("R6", "Bercak", "Berat", "-", 0.90, 0.10, "K3"),
    ("R7", "Sehat", "Semua", "-", 0.95, 0.05, "K0"),
    ("R8", "Bercak", "Semua", "Lembap", 0.60, 0.10, "K2"),
    ("R9", "Karat", "Semua", "Lembap", 0.60, 0.10, "K2"),
    ("R10", "Bercak", "Berat", "-", 0.70, 0.10, "K4"),
    ("R11", "Karat", "Berat", "-", 0.70, 0.10, "K4"),
]
REKOMENDASI = {
    "K0": "Tanaman tampak sehat. Tidak perlu pengendalian; lanjutkan pemantauan rutin.",
    "K1": "Pantau gejala secara berkala, buang daun yang terinfeksi, dan jaga lahan dari gulma dan sisa tanaman.",
    "K2": "Lakukan sanitasi lahan, atur jarak tanam dan drainase, dan pertimbangkan fungisida terdaftar sesuai anjuran penyuluh.",
    "K3": "Konsultasikan dengan penyuluh atau petugas pengamat organisme pengganggu tanaman dan lakukan pengendalian intensif sesuai label produk.",
    "K4": "Rencanakan rotasi tanaman, pengelolaan sisa tanaman, dan varietas yang lebih tahan untuk musim tanam berikutnya.",
}
NAMA_K = {"K0": "Tidak perlu pengendalian", "K1": "Pantau dan sanitasi", "K2": "Sanitasi dan kultur teknis",
          "K3": "Pengendalian intensif", "K4": "Rencana musim berikutnya"}


def kelas_keparahan(persen_lesi):
    if persen_lesi <= BATAS_RINGAN:
        return "Ringan"
    return "Sedang" if persen_lesi <= BATAS_SEDANG else "Berat"


def label_keyakinan(cf):
    if cf >= 0.8: return "sangat yakin"
    if cf >= 0.6: return "yakin"
    if cf >= 0.4: return "cukup yakin"
    return "kurang yakin"


def penalaran(proba, persen_lesi, cf_lembap=0.0, cf_keparahan=CF_KEPARAHAN):
    """proba: {'Karat':..,'Bercak':..,'Sehat':..}. Mengembalikan hasil forward chaining dengan CF."""
    sev = kelas_keparahan(persen_lesi)
    sisa = {k: 1.0 for k in REKOMENDASI}
    terpicu = []
    for rid, peny, kep, faktor, mb, md, kon in ATURAN:
        cf_peny = proba.get(peny, 0.0)
        cf_kep = 1.0 if kep == "Semua" else (cf_keparahan if kep == sev else 0.0)
        cf_fak = 1.0 if faktor == "-" else cf_lembap
        evidence = min(cf_peny, cf_kep, cf_fak)
        cf_aturan = evidence * (mb - md)
        if cf_aturan > 0:
            terpicu.append({"aturan": rid, "penyakit": peny, "keparahan": kep, "kesimpulan": kon,
                            "evidence": round(evidence, 3), "cf_pakar": round(mb - md, 2), "cf_aturan": round(cf_aturan, 3)})
            sisa[kon] *= (1.0 - cf_aturan)   # CF1 + CF2(1-CF1) berurutan = 1 - hasil kali (1 - CFi)
    gabungan = {k: 1.0 - v for k, v in sisa.items()}
    utama = max(("K0", "K1", "K2", "K3"), key=lambda k: gabungan[k])
    return {"keparahan": sev, "utama": utama, "cf_utama": gabungan[utama], "label": label_keyakinan(gabungan[utama]),
            "teks": REKOMENDASI[utama], "k4": gabungan["K4"] if gabungan["K4"] >= 0.30 else None,
            "cf_semua": gabungan, "aturan_terpicu": terpicu}
