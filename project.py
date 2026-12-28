from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "fetal_health.csv"
ARTIFACTS = ROOT / "artifacts"
TARGET = "fetal_health"
CLASSES = {1: "Normal", 2: "Suspect", 3: "Pathological"}
COLORS = ["#087B72", "#B8650B", "#BE4564"]
KAGGLE = "https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification"
UCI = "https://archive.ics.uci.edu/dataset/193/cardiotocography"

FEATURES = {
    "baseline value": "Denyut jantung basal (bpm)",
    "accelerations": "Akselerasi per detik",
    "fetal_movement": "Gerakan janin per detik",
    "uterine_contractions": "Kontraksi rahim per detik",
    "light_decelerations": "Deselerasi ringan per detik",
    "severe_decelerations": "Deselerasi berat per detik",
    "prolongued_decelerations": "Deselerasi memanjang per detik",
    "abnormal_short_term_variability": "Waktu variabilitas jangka pendek abnormal (%)",
    "mean_value_of_short_term_variability": "Rata-rata variabilitas jangka pendek",
    "percentage_of_time_with_abnormal_long_term_variability": "Waktu variabilitas jangka panjang abnormal (%)",
    "mean_value_of_long_term_variability": "Rata-rata variabilitas jangka panjang",
    "histogram_width": "Lebar histogram",
    "histogram_min": "Minimum histogram",
    "histogram_max": "Maksimum histogram",
    "histogram_number_of_peaks": "Jumlah puncak histogram",
    "histogram_number_of_zeroes": "Jumlah nol histogram",
    "histogram_mode": "Modus histogram",
    "histogram_mean": "Rata-rata histogram",
    "histogram_median": "Median histogram",
    "histogram_variance": "Varians histogram",
    "histogram_tendency": "Kecenderungan histogram",
}

BUSINESS_PROBLEM = (
    "Bagaimana fitur ringkasan kardiotokografi (CTG) dapat membantu membedakan tiga "
    "kategori kondisi janin yang diberi label oleh ahli? Proyek ini membuat prototipe "
    "edukasi untuk mengeksplorasi konsistensi klasifikasi tersebut."
)
DATA_PROBLEM = (
    "Prediksi label fetal_health (1 = Normal, 2 = Suspect, 3 = Pathological) dari "
    "21 fitur numerik CTG sebagai klasifikasi multikelas terawasi. Kelas Normal "
    "mendominasi dataset, sehingga pemilihan model mengutamakan macro F1."
)
LIMITATION = (
    "Prototipe edukasi. Hasil belum divalidasi pada populasi eksternal dan "
    "tidak boleh digunakan untuk diagnosis atau keputusan medis."
)


def read_data():
    frame = pd.read_csv(DATA_PATH)
    if frame.columns.tolist() != [*FEATURES, TARGET] or set(frame[TARGET]) != set(CLASSES):
        raise ValueError("Skema CSV berbeda dari dataset Fetal Health Classification.")
    return frame.astype({TARGET: int})


def clean_data(frame):
    eligible = frame.dropna()
    conflicts = eligible.groupby(list(FEATURES), dropna=False)[TARGET].transform("nunique") > 1
    return eligible.loc[~conflicts].drop_duplicates(subset=list(FEATURES))
