"""Aplikasi Streamlit: diagnosis bercak dan karat daun jagung dengan keparahan lesi dan Certainty Factor.
Jalankan:  streamlit run app.py
"""
import os, sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inti
import cf_engine as cf

st.set_page_config(page_title="Diagnosis daun jagung", page_icon="🌽", layout="centered")
st.title("Diagnosis penyakit daun jagung")
st.caption("Bercak daun abu-abu, karat daun, atau sehat, disertai tingkat keparahan dan rekomendasi pengendalian. "
           "Prototipe untuk tugas Kecerdasan Buatan (UAS), Universitas Halu Oleo.")

with st.expander("Cara pakai dan batasan", expanded=False):
    st.markdown(
        "- Unggah satu foto daun jagung yang jelas (satu daun, cahaya cukup, latar sederhana).\n"
        "- Sistem hanya mengenal tiga kondisi: **karat daun**, **bercak daun abu-abu**, dan **sehat**. "
        "Penyakit lain (misalnya hawar daun atau karat selatan) tidak dikenali.\n"
        "- Foto **tidak disimpan**; hanya diproses sementara di memori/berkas sementara lalu dihapus.\n"
        "- Nilai keyakinan (CF) pada aturan adalah estimasi awal dan belum divalidasi pakar. "
        "Hasil ini bantuan awal, bukan pengganti penyuluh pertanian.")

lembap = st.checkbox("Kelembapan tinggi (hujan atau embun berkepanjangan beberapa hari terakhir)", value=False,
                     help="Bila dicentang, aturan R8 dan R9 ikut dipakai (CF kelembapan 0,7). Isian ini tidak dipakai dalam percobaan di paper.")
up = st.file_uploader("Unggah foto daun (JPG atau PNG)", type=["jpg", "jpeg", "png"])

if up is not None:
    suffix = os.path.splitext(up.name)[1] or ".jpg"
    with st.spinner("Menganalisis..."):
        h = inti.analisis_bytes(up.getvalue(), suffix=suffix, kelembapan_tinggi=lembap)
    if h is None:
        st.error("Foto tidak dapat dibaca. Coba unggah berkas JPG atau PNG yang lain.")
        st.stop()

    c1, c2 = st.columns(2)
    c1.image(up, caption="Foto yang diunggah", use_container_width=True)
    c2.image(h["overlay"], caption="Lesi (merah) di dalam batas daun terdeteksi (kuning)", use_container_width=True)

    r = h["cf"]
    pred = h["prediksi"]
    p = h["proba"][pred]
    st.subheader(f"Hasil: {inti.NAMA_KELAS[pred]}")
    cols = st.columns(3)
    cols[0].metric("Probabilitas model", f"{p*100:.1f}%")
    cols[1].metric("Luas lesi", f"{h['persen_lesi']*100:.1f}%")
    cols[2].metric("Keparahan", r["keparahan"] if pred != "Sehat" else "-")

    st.markdown("**Probabilitas tiap kelas (SVM)**")
    st.bar_chart(pd.DataFrame({"Probabilitas": {inti.NAMA_KELAS[k]: v for k, v in h["proba"].items()}}))

    st.subheader("Rekomendasi")
    st.success(f"**{r['utama']} – {cf.NAMA_K[r['utama']]}**  \n{r['teks']}")
    st.write(f"Tingkat keyakinan sistem (CF): **{r['cf_utama']:.2f}** ({r['label']}).")
    if r["k4"] is not None:
        st.info(f"Tambahan (CF {r['k4']:.2f}): {cf.REKOMENDASI['K4']}")

    if h["porsi_daun"] < 0.20:
        st.warning("Daun yang terdeteksi hanya mengisi sebagian kecil foto, sehingga luas lesi dan keparahan "
                   "kurang andal. Foto satu daun lebih dekat dengan latar polos, lalu unggah ulang.")
    perlu_penyuluh = (r["cf_utama"] < 0.6) or (r["keparahan"] == "Berat" and pred != "Sehat") or p < 0.6
    if perlu_penyuluh:
        st.warning("Keyakinan rendah atau keparahan tinggi. Sebaiknya konsultasikan hasil ini dengan penyuluh "
                   "pertanian sebelum mengambil tindakan, dan foto ulang daun dengan cahaya yang lebih baik.")

    with st.expander("Bagaimana sistem sampai ke rekomendasi ini?"):
        st.write("Probabilitas SVM menjadi CF fakta penyakit, kelas keparahan dari rasio lesi memakai CF tetap 0,85, "
                 "lalu aturan IF–THEN dievaluasi dengan forward chaining. CF evidence adalah nilai minimum kondisi, "
                 "CF aturan = CF evidence × CF pakar, dan CF beberapa aturan yang mendukung kesimpulan yang sama digabung "
                 "dengan CF1 + CF2 × (1 − CF1).")
        if r["aturan_terpicu"]:
            st.dataframe(pd.DataFrame(r["aturan_terpicu"]), hide_index=True, use_container_width=True)
        st.write("CF gabungan tiap rekomendasi:",
                 {k: round(v, 3) for k, v in r["cf_semua"].items()})
else:
    st.info("Unggah foto daun jagung untuk memulai.")
