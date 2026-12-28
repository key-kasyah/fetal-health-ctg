import json
from math import isfinite

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from project import (
    ARTIFACTS, BUSINESS_PROBLEM, CLASSES, COLORS, DATA_PROBLEM, FEATURES,
    KAGGLE, LIMITATION, ROOT, TARGET, UCI, clean_data, read_data,
)


st.set_page_config(page_title="Analisis CTG Janin", page_icon="🫀", layout="wide")


@st.cache_data
def load_project():
    raw = read_data()
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text(encoding="utf-8"))
    links = json.loads((ROOT / "links.json").read_text(encoding="utf-8"))
    return raw, clean_data(raw), evaluation, links


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS / "model.joblib")


def class_color():
    return alt.Color(
        "Kelas:N", scale=alt.Scale(domain=list(CLASSES.values()), range=COLORS),
        legend=alt.Legend(orient="bottom"),
    )


def score_table(results):
    rows = []
    for name, result in results.items():
        macro = result["report"]["macro avg"]
        rows.append({
            "Model": name,
            "Macro F1 CV": result["cv"]["mean"],
            "SD CV": result["cv"]["std"],
            "Accuracy": result["accuracy"],
            "Precision macro": macro["precision"],
            "Recall macro": macro["recall"],
            "F1 macro": macro["f1-score"],
        })
    return pd.DataFrame(rows).set_index("Model").style.format("{:.2%}")


def overview(evaluation, links):
    st.title("Analisis Kesehatan Janin dari CTG")
    st.write("Proyek data mining untuk klasifikasi Normal, Suspect, dan Pathological.")
    winner = evaluation["winner"]
    result = evaluation["models"][winner]
    first, second, third = st.columns(3)
    first.metric("Rekaman Kaggle", f'{evaluation["raw_rows"]:,}'.replace(",", "."))
    second.metric("Akurasi uji", f'{result["accuracy"]:.2%}')
    third.metric("Macro F1 uji", f'{result["report"]["macro avg"]["f1-score"]:.2%}')

    st.subheader("1. Business problem dan data problem")
    st.markdown(f"**Business problem**  \n{BUSINESS_PROBLEM}")
    st.markdown(f"**Data problem**  \n{DATA_PROBLEM}")
    st.subheader("2. Algoritma pemodelan")
    st.write(
        "Logistic Regression dengan StandardScaler dan Random Forest dengan 300 pohon. "
        f"Keduanya memakai bobot kelas seimbang. {winner} dipilih berdasarkan rerata "
        "macro F1 validasi silang 5 fold pada data latih, kemudian disimpan sebagai model.joblib."
    )
    st.subheader("3. Hasil evaluasi")
    st.dataframe(score_table(evaluation["models"]))
    st.caption("Accuracy, precision, recall dan macro F1 pada tabel dihitung dari set uji. CV memakai data latih.")
    st.write("Rincian per kelas dan confusion matrix tersedia pada halaman Evaluasi Model.")
    st.subheader("4. URL proyek")
    columns = st.columns(2)
    for column, key, label in zip(columns, ("streamlit", "github"), ("Aplikasi Streamlit", "Repositori GitHub")):
        if links[key]:
            column.link_button(label, links[key])
            column.caption(links[key])
        else:
            column.caption(f"{label} belum dipublikasikan.")
    st.markdown(f"[Dataset Kaggle]({KAGGLE}) · [Dataset sumber UCI]({UCI})")
    st.info(LIMITATION)


def eda(raw, clean):
    st.title("Eksplorasi Data")
    st.write("Bandingkan distribusi kelas dan fitur pada rekaman kardiotokografi.")
    cards = st.columns(4)
    cards[0].metric("Baris asli", len(raw))
    cards[1].metric("Fitur numerik", len(FEATURES))
    cards[2].metric("Nilai kosong", int(raw.isna().sum().sum()))
    cards[3].metric("Duplikat persis", int(raw.duplicated().sum()))
    choice = st.radio("Dataset", ["Setelah pembersihan", "Data asli"], horizontal=True)
    data = (clean if choice == "Setelah pembersihan" else raw).assign(
        Kelas=lambda frame: frame[TARGET].map(CLASSES)
    )
    counts = data["Kelas"].value_counts().reindex(CLASSES.values()).rename_axis("Kelas").reset_index(name="Jumlah")
    counts["Proporsi"] = counts["Jumlah"] / len(data)
    st.subheader("Distribusi kelas")
    st.altair_chart(
        alt.Chart(counts).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("Jumlah:Q", title="Jumlah rekaman"),
            y=alt.Y("Kelas:N", sort=list(CLASSES.values()), title=None),
            color=class_color().legend(None),
            tooltip=["Kelas:N", "Jumlah:Q", alt.Tooltip("Proporsi:Q", format=".1%")],
        ).properties(height=205)
    )
    majority = counts.loc[counts["Jumlah"].idxmax()]
    st.caption(f'{majority["Kelas"]} mencakup {majority["Proporsi"]:.1%} dari {len(data):,} rekaman yang ditampilkan.')

    st.subheader("Distribusi dan hubungan fitur")
    selected = st.multiselect("Filter kelas", list(CLASSES.values()), default=list(CLASSES.values()))
    if not selected:
        st.info("Pilih minimal satu kelas untuk menampilkan grafik.")
        return
    filtered = data[data["Kelas"].isin(selected)]
    left, right = st.columns(2)
    x = left.selectbox("Fitur utama", list(FEATURES), format_func=FEATURES.get)
    y = right.selectbox("Fitur pembanding", list(FEATURES), index=7, format_func=FEATURES.get)
    histogram, scatter = st.tabs(["Histogram", "Scatter plot"])
    histogram.altair_chart(
        alt.Chart(filtered).mark_bar(opacity=0.65).encode(
            x=alt.X(field=x, type="quantitative", bin=alt.Bin(maxbins=30), title=FEATURES[x]),
            y=alt.Y("count():Q", stack=None, title="Jumlah rekaman"),
            color=class_color(), tooltip=["Kelas:N", alt.Tooltip("count():Q", title="Jumlah")],
        ).properties(height=320)
    )
    scatter.altair_chart(
        alt.Chart(filtered).mark_circle(size=45, opacity=0.5).encode(
            x=alt.X(field=x, type="quantitative", scale=alt.Scale(zero=False), title=FEATURES[x]),
            y=alt.Y(field=y, type="quantitative", scale=alt.Scale(zero=False), title=FEATURES[y]),
            color=class_color(), tooltip=["Kelas:N", *[
                alt.Tooltip(field=key, type="quantitative", title=FEATURES[key]) for key in dict.fromkeys([x, y])
            ]],
        ).properties(height=320).interactive()
    )
    with st.expander("Statistik dan pratinjau data"):
        st.dataframe(filtered[list(FEATURES)].describe().T.style.format("{:.4g}"))
        st.dataframe(filtered.head(50), hide_index=True)


def evaluate(evaluation):
    st.title("Evaluasi Model")
    st.write(
        f'Setelah pembersihan, {evaluation["clean_rows"]} baris dibagi secara stratifikasi '
        f'menjadi {evaluation["train_rows"]} data latih dan {evaluation["test_rows"]} data uji '
        "(80:20, seed 42). Kombinasi fitur identik tidak dapat muncul di kedua set."
    )
    st.success(f'Model tersimpan · {evaluation["winner"]}')
    st.dataframe(score_table(evaluation["models"]))
    st.caption("CV 5 fold dilakukan pada data latih. SD adalah simpangan baku skor antar-fold.")
    model = st.selectbox("Model untuk diperiksa", list(evaluation["models"]),
                         index=list(evaluation["models"]).index(evaluation["winner"]))
    result = evaluation["models"][model]
    names = list(CLASSES.values())
    left, right = st.columns(2)
    left.subheader("Confusion matrix")
    matrix = pd.DataFrame(result["matrix"], index=names, columns=names)
    matrix.index.name = "Aktual"
    long = matrix.reset_index().melt(id_vars="Aktual", var_name="Prediksi", value_name="Jumlah")
    base = alt.Chart(long).encode(
        x=alt.X("Prediksi:N", sort=names, title="Prediksi"),
        y=alt.Y("Aktual:N", sort=names, title="Aktual"),
        tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
    )
    heatmap = base.mark_rect().encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="tealblues"), legend=None)
    )
    labels = base.mark_text(fontSize=17).encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > long["Jumlah"].max() / 2, alt.value("white"), alt.value("#132B3C")),
    )
    left.altair_chart((heatmap + labels).properties(height=245))
    right.subheader("Metrik per kelas")
    report = pd.DataFrame(result["report"]).T.loc[names + ["macro avg", "weighted avg"]]
    report.index = names + ["Rata-rata macro", "Rata-rata tertimbang"]
    right.dataframe(report.style.format({
        "precision": "{:.2%}", "recall": "{:.2%}", "f1-score": "{:.2%}", "support": "{:.0f}",
    }))
    right.caption("Support menunjukkan jumlah data uji pada setiap kelas.")
    pathological = result["report"]["Pathological"]
    st.write(
        f'Pada kelas Pathological, model mengenali {matrix.loc["Pathological", "Pathological"]} '
        f'dari {int(pathological["support"])} contoh uji (recall {pathological["recall"]:.2%}).'
    )
    st.caption("Macro F1 memberi bobot yang sama pada setiap kelas. Silhouette Score digunakan untuk clustering.")


def predict(evaluation):
    st.title("Simulasi Klasifikasi")
    st.info(LIMITATION)
    st.write(f'Prediksi satu rekaman dengan model {evaluation["winner"]}. Edit fitur atau gunakan contoh dari set uji.')
    example = st.selectbox("Contoh berdasarkan label asli", list(evaluation["examples"]))
    values = evaluation["examples"][example]
    with st.form(f"predict_{example}"):
        columns = st.columns(3)
        inputs = {}
        for index, (key, label) in enumerate(FEATURES.items()):
            inputs[key] = columns[index // 7].number_input(
                label, value=float(values[key]), step=0.001, format="%.3f", key=f"{example}-{key}"
            )
        submitted = st.form_submit_button("Jalankan prediksi", type="primary")
    if not submitted:
        return
    if any(value is None or not isfinite(value) for value in inputs.values()):
        st.error("Isi semua fitur dengan angka yang valid.")
        return
    outside = [FEATURES[key] for key, value in inputs.items()
               if not evaluation["ranges"][key]["min"] <= value <= evaluation["ranges"][key]["max"]]
    if outside:
        st.warning("Di luar rentang data latih · " + ", ".join(outside))
    model = load_model()
    sample = pd.DataFrame([inputs], columns=list(FEATURES))
    label = CLASSES[int(model.predict(sample)[0])]
    st.subheader(f"Hasil prediksi · {label}")
    if inputs == values:
        st.write(f"Label asli contoh · {example}")
    probabilities = model.predict_proba(sample)[0]
    table = pd.DataFrame({"Kelas": [CLASSES[int(code)] for code in model.classes_], "Skor": probabilities})
    st.dataframe(table.style.format({"Skor": "{:.2%}"}), hide_index=True)
    st.caption("Skor probabilitas keluaran model belum dikalibrasi.")


raw, clean, evaluation, links = load_project()
st.sidebar.title("Analisis CTG")
st.sidebar.caption("Proyek Data Mining")
st.navigation([
    st.Page(lambda: overview(evaluation, links), title="Ringkasan Proyek", icon=":material/home:", default=True),
    st.Page(lambda: eda(raw, clean), title="Eksplorasi Data (EDA)", icon=":material/insights:", url_path="eda"),
    st.Page(lambda: evaluate(evaluation), title="Evaluasi Model", icon=":material/analytics:", url_path="evaluasi"),
    st.Page(lambda: predict(evaluation), title="Simulasi Klasifikasi", icon=":material/science:", url_path="simulasi"),
]).run()
