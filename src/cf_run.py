import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, joblib, json
d = pd.read_csv("hasil_fitur.csv")
FEATS = [c for c in d.columns if c not in ("nama_file","sumber","kelas","split","fold")]
tr = d[d.split=="Latih"]; te = d[d.split=="Uji"].reset_index(drop=True)
m = joblib.load("best_models.joblib")["SVM"]
# batas keparahan: tersil (33,3% dan 66,7%) persen_lesi pada data Latih yang sakit
sick = tr[tr.kelas!="Sehat"].persen_lesi
t1, t2 = np.percentile(sick,[100/3,200/3]); print("batas keparahan", round(t1,4), round(t2,4))
def sev(x): return "Ringan" if x<=t1 else ("Sedang" if x<=t2 else "Berat")
# distribusi keparahan di Latih per penyakit
trs = tr[tr.kelas!="Sehat"].assign(s=lambda z: z.persen_lesi.map(sev))
print(pd.crosstab(trs.kelas, trs.s)[["Ringan","Sedang","Berat"]])
# aturan: (id, penyakit, keparahan, faktor, MB, MD, konklusi)
R = [("R1","Karat","Ringan","-",.7,.1,"K1"),("R2","Karat","Sedang","-",.8,.1,"K2"),("R3","Karat","Berat","-",.9,.1,"K3"),
     ("R4","Bercak","Ringan","-",.7,.1,"K1"),("R5","Bercak","Sedang","-",.8,.1,"K2"),("R6","Bercak","Berat","-",.9,.1,"K3"),
     ("R7","Sehat","Semua","-",.95,.05,"K0"),("R8","Bercak","Semua","Lembap",.6,.1,"K2"),("R9","Karat","Semua","Lembap",.6,.1,"K2"),
     ("R10","Bercak","Berat","-",.7,.1,"K4"),("R11","Karat","Berat","-",.7,.1,"K4")]
CF_SEV, CF_HUM = 0.85, 0.0   # keparahan: asumsi; kelembapan: tidak ada data -> 0
def infer(prob, lesi):
    s = sev(lesi); out = {}
    for rid,p,k,f,mb,md,kon in R:
        e = min(prob[p], 1.0 if k=="Semua" else (CF_SEV if k==s else 0.0), 1.0 if f=="-" else CF_HUM)
        c = e*(mb-md)
        out[kon] = 1-(1-out.get(kon,0))*(1-c)   # setara CF1+CF2(1-CF1)
    main = max(["K0","K1","K2","K3"], key=lambda k: out.get(k,0))
    return s, main, out[main], out.get("K4",0)
P = m.predict_proba(te[FEATS]); cls = list(m.classes_)
rows=[]
for i,r in te.iterrows():
    pr = dict(zip(cls,P[i])); s,main,cf,k4 = infer(pr, r.persen_lesi)
    # rekomendasi acuan: dari kelas sebenarnya (keparahan sama), probabilitas 1
    _,ref,_,_ = infer({"Karat":1.0*(r.kelas=="Karat"),"Bercak":1.0*(r.kelas=="Bercak"),"Sehat":1.0*(r.kelas=="Sehat")}, r.persen_lesi)
    rows.append((r.nama_file,r.kelas,max(pr,key=pr.get),round(max(pr.values()),3),s,main,round(cf,3),round(k4,3),ref))
o = pd.DataFrame(rows, columns=["file","kelas","prediksi","prob","keparahan","rekomendasi","CF","CF_K4","rek_acuan"])
print("rekomendasi:\n", o.rekomendasi.value_counts().to_dict())
print("sesuai acuan (kelas sebenarnya):", (o.rekomendasi==o.rek_acuan).mean().round(3), (o.rekomendasi==o.rek_acuan).sum(), "/", len(o))
print("CF rata-rata:", o.CF.mean().round(3), "median", o.CF.median().round(3))
bins = pd.cut(o.CF,[-1,.4,.6,.8,2],labels=["Kurang","Cukup","Yakin","Sangat"]); print(bins.value_counts().to_dict())
print("salah-prediksi penyakit:", (o.kelas!=o.prediksi).sum(), "-> rekomendasi salah dari itu:", ((o.kelas!=o.prediksi)&(o.rekomendasi!=o.rek_acuan)).sum())
print("CF rata-rata benar vs salah prediksi:", o[o.kelas==o.prediksi].CF.mean().round(3), o[o.kelas!=o.prediksi].CF.mean().round(3))
print("prob rata-rata benar vs salah:", o[o.kelas==o.prediksi].prob.mean().round(3), o[o.kelas!=o.prediksi].prob.mean().round(3))
print("K4 terpicu (CF>=0.30):", (o.CF_K4>=0.3).sum())
print(o[(o.kelas=="Karat")&(o.kelas==o.prediksi)].sort_values("CF").iloc[[0,len(o)//10]].to_string())
o.to_csv("hasil_cf_uji.csv", index=False)
