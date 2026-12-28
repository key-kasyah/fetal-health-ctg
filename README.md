# Analisis Kesehatan Janin dari CTG

Aplikasi Streamlit untuk proyek data mining klasifikasi kesehatan janin dari 21 fitur kardiotokografi (CTG). Aplikasi menyediakan ringkasan proyek, EDA interaktif, evaluasi dua model, dan simulasi prediksi dengan 21 fitur yang dapat disunting.

## 1. Business problem dan data problem

**Business problem**

Bagaimana fitur ringkasan CTG dapat membantu membedakan tiga kategori kondisi janin yang diberi label oleh ahli? Proyek ini menggunakan data historis untuk mendemonstrasikan klasifikasi dan menilai kesalahan pada setiap kelas.

**Data problem**

Prediksi `fetal_health` sebagai klasifikasi terawasi multikelas (1 = Normal, 2 = Suspect, 3 = Pathological). CSV memuat 2.126 rekaman, 21 fitur numerik dan satu target. Data asli terdiri dari 1.655 Normal, 295 Suspect, dan 176 Pathological. Macro F1 dipakai karena setiap kelas memiliki bobot yang sama pada perhitungan skor.

## 2. Algoritma dan metode

- **Logistic Regression** menggunakan `StandardScaler` di dalam pipeline dan bobot kelas seimbang.
- **Random Forest** menggunakan 300 pohon dan bobot kelas seimbang.

Setelah menghapus 13 duplikat persis dan 4 baris dengan fitur identik serta label yang bertentangan, 2.109 rekaman dibagi secara stratifikasi menjadi 1.687 latih dan 422 uji dengan seed 42. Pemilihan model memakai rerata macro F1 validasi silang stratifikasi 5 fold pada data latih. Model yang dipilih, **Random Forest**, dilatih dengan seluruh set latih dan disimpan pada `artifacts/model.joblib`. Kedua model dievaluasi pada set uji yang sama.

## 3. Evaluasi model

| Model | Macro F1 CV | Accuracy uji | Precision macro uji | Recall macro uji | F1 macro uji |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 78,43% | 87,20% | 74,69% | 85,16% | 78,77% |
| Random Forest | 88,53% | 94,55% | 93,79% | 87,54% | 90,33% |

**Confusion matrix Random Forest**

Baris adalah label aktual. Kolom adalah prediksi.

| Aktual / Prediksi | Normal | Suspect | Pathological |
|---|---:|---:|---:|
| Normal | 325 | 4 | 0 |
| Suspect | 15 | 42 | 1 |
| Pathological | 2 | 1 | 32 |

Random Forest mengenali 32 dari 35 contoh Pathological (recall 91,43%) dan 42 dari 58 contoh Suspect (recall 72,41%). Kedua confusion matrix dan metrik per kelas tersedia pada halaman **Evaluasi Model**. Silhouette Score digunakan untuk clustering, sedangkan proyek ini mengerjakan klasifikasi.

## 4. URL proyek

- [Repositori GitHub](https://github.com/key-kasyah/fetal-health-ctg)
- [Aplikasi Streamlit](https://fetal-health-ctg-key-kasyah.streamlit.app/)

## Menjalankan aplikasi

Gunakan Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jalankan `python train.py` untuk mengulang pelatihan dan membuat ulang artefak model serta evaluasi. Untuk Streamlit Community Cloud, pilih repo ini, branch `main`, main file `app.py`, dan Python 3.12 melalui **Advanced settings**. URL publik yang tampil setelah deployment dapat dicatat di `links.json`. [Panduan deployment Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Sumber data dan batasan

File `data/fetal_health.csv` berasal dari [Fetal Health Classification di Kaggle](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification). Seluruh nilai dan urutan rekaman cocok dengan fitur UCI dan target NSP. Versi Kaggle menamai ulang kolom dan menghilangkan label pola morfologis `CLASS`.

Campos, D. & Bernardes, J. (2000). *Cardiotocography* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C51S4N](https://doi.org/10.24432/C51S4N). Dataset sumber berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Prototipe edukasi. Hasil belum divalidasi pada populasi eksternal dan tidak boleh digunakan untuk diagnosis atau keputusan medis.
