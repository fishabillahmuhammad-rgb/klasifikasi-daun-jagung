# Klasifikasi Bercak dan Karat Daun Jagung Berdasarkan Keparahan Lesi serta Penalaran Certainty Factor

Proyek Final (UAS) Kecerdasan Buatan (EEA63032), Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo.

- Penulis: Muhammad Fishabillah (E1E125021)
- Dosen: Rizal Adi Saputra, S.T., M.Kom.

## Ringkasan

Sistem menerima foto daun jagung dan menghasilkan:
1. kelas penyakit (karat daun, bercak daun, sehat) memakai **SVM RBF** dan **Random Forest** (keduanya dibandingkan),
2. tingkat keparahan (ringan, sedang, berat) dari persentase area lesi hasil segmentasi warna,
3. rekomendasi pengendalian lewat **11 aturan IF-THEN**, *forward chaining*, dan **Certainty Factor**.

## Hasil utama (225 citra uji, 1.500 citra total)

| Model | Akurasi uji | F1 makro uji | F1 makro CV 5-fold |
|---|---|---|---|
| SVM RBF (C=100, gamma=0,01) | 0,916 | 0,915 | 0,923 ± 0,009 |
| Random Forest (300 pohon, depth 10) | 0,911 | 0,911 | 0,913 ± 0,020 |
| Pembanding (nearest centroid) | 0,729 | - | - |

Rekomendasi CF sesuai rekomendasi acuan (dari kelas sebenarnya) pada 220 dari 225 citra uji (97,8%).
Angka lengkap: `hasil/hasil_model.json` dan `hasil/hasil_cf_uji.csv`.

## Struktur folder

```
src/        skrip eksperimen
  extract_features.py   foto -> 16 fitur (segmentasi, warna, GLCM)
  train_models.py       SVM dan RF, GridSearchCV, evaluasi
  cf_run.py             forward chaining + Certainty Factor pada data uji
  pilah_foto.py         menyalin 1.500 foto terpilih sesuai daftar
aplikasi/   aplikasi Streamlit (upload foto -> diagnosis -> rekomendasi)
data/       daftar_foto_terpilih.csv (nama file, kelas, split, fold) dan hasil_fitur.csv
hasil/      keluaran eksperimen
gambar/     arsitektur sistem, contoh segmentasi, confusion matrix, tangkapan layar aplikasi
docs/       paper
```

## Data

Foto **tidak** disimpan di repositori ini. Sumber: dataset Kaggle *Corn or Maize Leaf Disease Dataset*
(gabungan PlantVillage dan PlantDoc, diunggah oleh smaranjitghose):
https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset
Lisensi: Data files © Original Authors (hak cipta tetap pada pembuat asli PlantVillage dan PlantDoc). Foto tidak disertakan di repositori ini.

Dipakai 500 foto per kelas (Common Rust = Karat, Gray Leaf Spot = Bercak, Healthy = Sehat), dipilih acak dengan seed 42.
`data/daftar_foto_terpilih.csv` memuat foto mana yang dipakai dan pembagiannya (70% latih, 15% validasi, 15% uji; 5 fold di dalam data latih).
Kelas Blight tidak dipakai karena di luar judul.

## Cara mereproduksi

```bash
pip install -r requirements.txt

# 1. unduh dataset dari Kaggle dan ekstrak ke dataset_asli/ (struktur: Common_Rust/, Gray_Leaf_Spot/, Healthy/)
# 2. (opsional) ekstraksi fitur dari foto; hasilnya sudah ada di data/hasil_fitur.csv
python src/extract_features.py --input dataset_asli --output hasil_fitur

# 3. latih dan evaluasi (dijalankan dari folder yang berisi hasil_fitur.csv)
cp data/hasil_fitur.csv . 
python src/train_models.py      # menulis hasil_model.json dan best_models.joblib
python src/cf_run.py            # menulis hasil_cf_uji.csv
```

Dengan `hasil_fitur.csv` yang disertakan, langkah 3 menghasilkan angka yang sama dengan paper.

## Menjalankan aplikasi

```bash
cd aplikasi
pip install -r requirements.txt
streamlit run app.py
```

Foto yang diunggah dianalisis lalu dihapus, tidak disimpan.

## Keterbatasan

- Foto PlantVillage berlatar seragam; kinerja pada foto lapangan belum diuji.
- Segmentasi daun gagal (mask < 20% bingkai) pada sebagian citra; aplikasi memberi peringatan.
- Batas keparahan berasal dari tersil data latih, bukan standar pakar; MB/MD aturan adalah estimasi awal yang belum divalidasi pakar.
- Hanya tiga kondisi yang dikenali. Bukan pengganti penyuluh pertanian.

## Etika dan SDGs

Mendukung SDG 2 (Tanpa Kelaparan). Tidak ada data pribadi; sistem adalah alat bantu, keputusan akhir tetap pada petani atau penyuluh.

## Penggunaan AI

Claude (Anthropic) dipakai untuk membantu menulis skrip, templat spreadsheet, aplikasi Streamlit, draf awal paper, dan mencari rujukan. Angka dalam paper berasal dari menjalankan skrip di repositori ini, dan rujukan diperiksa pada halaman penerbit atau indeks.
#   k l a s i f i k a s i - d a u n - j a g u n g 
Aplikasi untuk demo klik link ini > https://klasifikasi-daun-jagung-ney79e8edzv8nq8n5etwsp.streamlit.app/
 
 
