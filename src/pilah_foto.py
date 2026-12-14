"""
pilah_foto.py
Menyalin 1.500 foto terpilih dari dataset asli ke folder baru (mis. Google Drive),
tersusun per split dan kelas:
    TUJUAN/Latih/Karat_Daun/...   TUJUAN/Latih/Bercak_Daun/...   TUJUAN/Latih/Sehat/...
    TUJUAN/Validasi/...           TUJUAN/Uji/...

Contoh di Google Colab (Drive sudah di-mount, dataset asli sudah diekstrak ke /content/data):
    from google.colab import drive; drive.mount('/content/drive')
    !python pilah_foto.py --sumber /content/data --daftar daftar_foto_terpilih.csv \
        --tujuan "/content/drive/MyDrive/dataset_jagung"
"""
import argparse, os, shutil, sys
import pandas as pd

SUB_ASAL = {"Karat": ("rust", "karat"), "Bercak": ("gray", "cercospora", "bercak"), "Sehat": ("healthy", "sehat")}
NAMA_BARU = {"Karat": "Karat_Daun", "Bercak": "Bercak_Daun", "Sehat": "Sehat"}

ap = argparse.ArgumentParser()
ap.add_argument("--sumber", required=True, help="folder dataset asli (berisi Common_Rust, Gray_Leaf_Spot, Healthy, Blight)")
ap.add_argument("--daftar", default="daftar_foto_terpilih.csv")
ap.add_argument("--tujuan", required=True)
a = ap.parse_args()

# petakan kelas -> folder asal
folder = {}
for d in os.listdir(a.sumber):
    if os.path.isdir(os.path.join(a.sumber, d)):
        for k, kata in SUB_ASAL.items():
            if any(x in d.lower() for x in kata):
                folder[k] = os.path.join(a.sumber, d)
if len(folder) < 3:
    sys.exit(f"Folder kelas tidak lengkap di {a.sumber}: {folder}")

df = pd.read_csv(a.daftar)
hilang = 0
for r in df.itertuples():
    src = os.path.join(folder[r.kelas], r.nama_file)
    if not os.path.exists(src):
        hilang += 1
        continue
    dst = os.path.join(a.tujuan, r.split, NAMA_BARU[r.kelas])
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(src, os.path.join(dst, r.nama_file))
print(f"Selesai: {len(df) - hilang} foto disalin, {hilang} tidak ditemukan.")
print(df.groupby(["split", "kelas"]).size().unstack())
