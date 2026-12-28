import json
from html import escape
from math import ceil, isfinite

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from project import (
    ARTIFACTS, BUSINESS_PROBLEM, CLASSES, COLORS, DATA_PROBLEM, FEATURES,
    KAGGLE, ROOT, TARGET, UCI, clean_data, read_data,
)


st.set_page_config(page_title="Analisis CTG Janin", page_icon="🫀", layout="wide")
st.html(ROOT / "style.css")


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


def page_intro(title, description, *, hero=False):
    style = "ctg-hero" if hero else "ctg-page"
    trace = (
        '<figure class="ctg-signal" aria-label="Monitor simulasi CTG">'
        '<div class="ctg-signal-chart" aria-hidden="true">'
        '<div class="ctg-signal-ticks"><span>160</span><span>140</span><span>120</span><span>100</span></div>'
        '<div class="ctg-signal-grid"><div class="ctg-trace"></div></div>'
        "</div>"
        '<div class="ctg-signal-axis" aria-hidden="true"><span>bpm</span><span>Waktu →</span></div>'
        "</figure>"
    ) if hero else ""
    st.html(
        f'<div class="{style}"><div class="ctg-copy">'
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></div>{trace}</div>"
    )


def metric_cards(*items):
    cards = "".join(
        f'<div class="ctg-metric"><dt>{escape(label)}</dt>'
        f"<dd>{escape(str(value))}</dd></div>"
        for label, value in items
    )
    st.html(f'<dl class="ctg-metrics ctg-metrics-{len(items)}" style="--metric-count:{len(items)}">{cards}</dl>')


def chart_style(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            domain=False, ticks=False, gridColor="#dce5de", labelColor="#496056",
            titleColor="#294b3d", labelPadding=8, titlePadding=12, labelFontSize=12,
        )
        .configure_legend(labelColor="#294b3d", titleColor="#294b3d", labelFontSize=12)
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


def distribution_chart(counts, axis_max, tick_step):
    bars = []
    for row, color in zip(counts.itertuples(index=False), COLORS):
        label = escape(row.Kelas)
        details = f"{row.Jumlah:,}".replace(",", ".") + f" rekaman ({row.Proporsi:.1%})"
        bars.append(
            f'<div class="ctg-distribution-row"><dt>{label}</dt>'
            f'<dd><span class="ctg-distribution-value">{details}</span>'
            f'<div class="ctg-distribution-bar" aria-hidden="true" title="{label} · {details}" '
            f'style="width:{row.Jumlah / axis_max:.6%};background:{color}"></div></dd></div>'
        )
    ticks = "".join(
        f'<span style="left:{tick / axis_max:.6%}">{tick:,}</span>'
        for tick in range(0, axis_max + 1, tick_step)
    )
    return (
        f'<figure class="ctg-distribution" style="--ctg-grid-step:{tick_step / axis_max:.6%}">'
        f'<dl>{"".join(bars)}</dl>'
        f'<div class="ctg-distribution-axis" aria-hidden="true">{ticks}</div>'
        '<figcaption>Jumlah rekaman</figcaption></figure>'
    )


def overview(evaluation, links):
    page_intro(
        "Analisis Kesehatan Janin dari CTG",
        "Klasifikasi rekaman kardiotokografi ke dalam kategori Normal, Suspect, dan Pathological.",
        hero=True,
    )
    winner = evaluation["winner"]
    result = evaluation["models"][winner]
    metric_cards(
        ("Rekaman Kaggle", f'{evaluation["raw_rows"]:,}'.replace(",", ".")),
        ("Akurasi uji", f'{result["accuracy"]:.2%}'),
        ("Macro F1 uji", f'{result["report"]["macro avg"]["f1-score"]:.2%}'),
    )
    problem, modeling = st.columns([1.18, 1], gap="medium")
    with problem.container(border=True, key="panel_problem"):
        st.subheader("1. Business problem dan data problem")
        st.markdown(f"**Business problem**\n\n{BUSINESS_PROBLEM}")
        st.markdown(f"**Data problem**\n\n{DATA_PROBLEM}")
    with modeling.container(border=True, key="panel_modeling"):
        st.subheader("2. Algoritma pemodelan")
        st.markdown(
            "- **Logistic Regression** memakai StandardScaler dan bobot kelas seimbang.\n"
            "- **Random Forest** memakai 300 pohon dan bobot kelas seimbang."
        )
        st.write(
            f"{winner} dipilih berdasarkan rerata macro F1 validasi silang 5 fold pada data latih "
            "dan disimpan sebagai model.joblib."
        )
    with st.container(border=True, key="panel_overview_scores"):
        st.subheader("3. Hasil evaluasi")
        st.dataframe(score_table(evaluation["models"]), width="stretch")
        st.caption("Accuracy, precision, recall dan macro F1 pada tabel dihitung dari set uji. CV memakai data latih.")
        st.page_link(pages[2], label="Lihat metrik per kelas dan confusion matrix", icon=":material/arrow_forward:")
    with st.container(border=True, key="panel_links"):
        st.subheader("4. URL proyek")
        columns = st.columns(2)
        for column, key, label, icon in zip(
            columns, ("streamlit", "github"), ("Aplikasi Streamlit", "Repositori GitHub"),
            (":material/language:", ":material/code:"),
        ):
            if links[key]:
                column.link_button(label, links[key], icon=icon, width="stretch")
                column.caption(links[key])
            else:
                column.caption(f"{label} belum dipublikasikan.")
        st.markdown(f"[Dataset Kaggle]({KAGGLE}) · [Dataset sumber UCI]({UCI})")


def eda(raw, clean):
    page_intro("Eksplorasi Data", "Bandingkan distribusi kelas dan fitur pada rekaman kardiotokografi.")
    metric_cards(
        ("Baris asli", f"{len(raw):,}".replace(",", ".")), ("Fitur numerik", len(FEATURES)),
        ("Nilai kosong", int(raw.isna().sum().sum())), ("Duplikat persis", int(raw.duplicated().sum())),
    )
    distribution = st.container(border=True, key="panel_distribution")
    distribution.subheader("Distribusi kelas")
    choice = distribution.radio("Dataset", ["Setelah pembersihan", "Data asli"], horizontal=True)
    data = (clean if choice == "Setelah pembersihan" else raw).assign(
        Kelas=lambda frame: frame[TARGET].map(CLASSES)
    )
    counts = data["Kelas"].value_counts().reindex(CLASSES.values()).rename_axis("Kelas").reset_index(name="Jumlah")
    counts["Proporsi"] = counts["Jumlah"] / len(data)
    tick_step = 200
    axis_max = ceil(raw[TARGET].value_counts().max() / tick_step) * tick_step
    distribution.html(distribution_chart(counts, axis_max, tick_step))
    majority = counts.loc[counts["Jumlah"].idxmax()]
    record_count = f"{len(data):,}".replace(",", ".")
    distribution.html(
        f'<div class="ctg-finding"><strong>{escape(majority["Kelas"])}</strong> mencakup '
        f'{majority["Proporsi"]:.1%} dari {record_count} rekaman yang ditampilkan.</div>'
    )
    raw_counts = raw[TARGET].map(CLASSES).value_counts().reindex(CLASSES.values(), fill_value=0)
    clean_counts = clean[TARGET].map(CLASSES).value_counts().reindex(CLASSES.values(), fill_value=0)
    comparison_rows = "".join(
        "<tr>"
        f"<th scope=\"row\">{escape(label)}</th>"
        f"<td>{int(raw_counts[label]):,}</td>"
        f"<td>{int(clean_counts[label]):,}</td>"
        f"<td class=\"ctg-change\">{int(clean_counts[label] - raw_counts[label]):+,}</td>"
        "</tr>"
        for label in CLASSES.values()
    )
    distribution.html(
        '<div class="ctg-compare-wrap"><div class="ctg-compare-heading">'
        '<strong>Perubahan setelah pembersihan</strong>'
        '<span>Angka negatif menunjukkan rekaman yang dihapus.</span></div>'
        '<table class="ctg-compare"><thead><tr><th>Kelas</th><th>Data asli</th>'
        '<th>Setelah dibersihkan</th><th>Selisih</th></tr></thead>'
        f'<tbody>{comparison_rows}</tbody></table></div>'
    )

    exploration = st.container(border=True, key="panel_exploration")
    exploration.subheader("Distribusi dan hubungan fitur")
    selected = exploration.multiselect("Filter kelas", list(CLASSES.values()), default=list(CLASSES.values()))
    if not selected:
        exploration.info("Pilih minimal satu kelas untuk menampilkan grafik.")
        return
    filtered = data[data["Kelas"].isin(selected)]
    left, right = exploration.columns(2)
    x = left.selectbox("Fitur utama", list(FEATURES), format_func=FEATURES.get)
    y = right.selectbox("Fitur pembanding", list(FEATURES), index=7, format_func=FEATURES.get)
    histogram, scatter = exploration.tabs(["Histogram", "Scatter plot"])
    histogram.altair_chart(chart_style(
        alt.Chart(filtered).mark_bar(opacity=0.65).encode(
            x=alt.X(field=x, type="quantitative", bin=alt.Bin(maxbins=30), title=FEATURES[x]),
            y=alt.Y("count():Q", stack=None, title="Jumlah rekaman"),
            color=class_color(), tooltip=["Kelas:N", alt.Tooltip("count():Q", title="Jumlah")],
        ).properties(height=320)
    ), theme=None, width="stretch")
    scatter.altair_chart(chart_style(
        alt.Chart(filtered).mark_circle(size=45, opacity=0.5).encode(
            x=alt.X(field=x, type="quantitative", scale=alt.Scale(zero=False), title=FEATURES[x]),
            y=alt.Y(field=y, type="quantitative", scale=alt.Scale(zero=False), title=FEATURES[y]),
            color=class_color(), tooltip=["Kelas:N", *[
                alt.Tooltip(field=key, type="quantitative", title=FEATURES[key]) for key in dict.fromkeys([x, y])
            ]],
        ).properties(height=320).interactive()
    ), theme=None, width="stretch")
    with st.expander("Statistik dan pratinjau data"):
        st.dataframe(filtered[list(FEATURES)].describe().T.style.format("{:.4g}"))
        st.dataframe(filtered.head(50), hide_index=True)


def evaluate(evaluation):
    page_intro(
        "Evaluasi Model",
        "Bandingkan skor validasi silang dan periksa jenis kesalahan yang dibuat setiap model pada data uji.",
    )
    winner = evaluation["winner"]
    metric_cards(
        ("Rekaman latih", f'{evaluation["train_rows"]:,}'.replace(",", ".")),
        ("Rekaman uji", evaluation["test_rows"]),
        ("Macro F1 CV terbaik", f'{evaluation["models"][winner]["cv"]["mean"]:.2%}'),
    )
    with st.container(border=True, key="panel_model_scores"):
        st.subheader("Perbandingan dua model")
        st.html(f'<div class="ctg-finding">Model tersimpan <strong>{escape(winner)}</strong></div>')
        st.dataframe(score_table(evaluation["models"]), width="stretch")
        st.caption(
            "Set latih dan uji dibagi secara stratifikasi (80:20, seed 42) setelah menghapus "
            "duplikat persis dan baris dengan fitur identik serta label yang bertentangan. "
            "CV 5 fold dilakukan pada set latih. SD menunjukkan simpangan baku skor antar-fold."
        )
    model = st.selectbox(
        "Model untuk diperiksa", list(evaluation["models"]),
        index=list(evaluation["models"]).index(winner),
    )
    result = evaluation["models"][model]
    model_key = model.lower().replace(" ", "_")
    names = list(CLASSES.values())
    matrix_column, report_column = st.columns([1, 1.2], gap="medium")
    left = matrix_column.container(border=True, key=f"panel_matrix_{model_key}")
    right = report_column.container(border=True, key=f"panel_report_{model_key}")
    left.subheader("Confusion matrix")
    matrix = pd.DataFrame(result["matrix"], index=names, columns=names)
    matrix.index.name = "Aktual"
    long = matrix.reset_index().melt(id_vars="Aktual", var_name="Prediksi", value_name="Jumlah")
    base = alt.Chart(long).encode(
        x=alt.X("Prediksi:N", sort=names, title="Prediksi", axis=alt.Axis(labelAngle=0, labelLimit=85)),
        y=alt.Y("Aktual:N", sort=names, title="Aktual"),
        tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
    )
    heatmap = base.mark_rect(cornerRadius=5, stroke="white", strokeWidth=3).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#e7f3ef", "#09645a"], type="sqrt"), legend=None)
    )
    # Vega expressions need a numeric literal rather than a NumPy scalar representation.
    contrast_threshold = int(long["Jumlah"].max()) * 0.4
    labels = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > contrast_threshold, alt.value("white"), alt.value("#142e32")),
    )
    left.altair_chart(chart_style((heatmap + labels).properties(height=235)), theme=None, width="stretch")
    right.subheader("Metrik per kelas")
    report = pd.DataFrame(result["report"]).T.loc[names + ["macro avg", "weighted avg"]]
    report.index = names + ["Rata-rata macro", "Rata-rata tertimbang"]
    right.dataframe(report.style.format({
        "precision": "{:.2%}", "recall": "{:.2%}", "f1-score": "{:.2%}", "support": "{:.0f}",
    }))
    right.caption("Support menunjukkan jumlah data uji pada setiap kelas.")
    pathological = result["report"]["Pathological"]
    left.html(
        '<div class="ctg-finding">Pathological <strong>'
        f'{matrix.loc["Pathological", "Pathological"]} dari {int(pathological["support"])}'
        f'</strong> contoh dikenali (recall {pathological["recall"]:.2%}).</div>'
    )
    st.caption("Macro F1 memberi bobot yang sama pada setiap kelas. Silhouette Score digunakan untuk clustering.")


def predict(evaluation):
    page_intro(
        "Simulasi Klasifikasi",
        f'Isi fitur di ketiga tab atau pilih contoh dari set uji untuk menjalankan model {evaluation["winner"]}.',
    )
    st.caption("Simulasi untuk pembelajaran. Hasil prediksi bukan diagnosis medis.")
    examples = evaluation["examples"]
    example = st.selectbox(
        "Mode pengisian", ["Isi manual", *examples],
        format_func=lambda name: f"Contoh {name}" if name in examples else name,
    )
    values = examples.get(example, {})
    with st.form(f"predict_{example}"):
        st.subheader("Fitur rekaman CTG")
        st.caption("Rentang setiap fitur menggunakan nilai minimum dan maksimum pada data latih.")
        activity, variability, histogram = st.container(key="ctg_feature_tabs").tabs(
            ["Aktivitas CTG", "Variabilitas", "Histogram"]
        )
        inputs = {}
        features = list(FEATURES.items())
        for tab, group in zip(
            (activity, variability, histogram), (features[:7], features[7:11], features[11:]),
        ):
            columns = tab.columns(2)
            for index, (key, label) in enumerate(group):
                limits = evaluation["ranges"][key]
                minimum, maximum = float(limits["min"]), float(limits["max"])
                low = f"{minimum:g}".replace(".", ",")
                high = f"{maximum:g}".replace(".", ",")
                hint = f'{examples["Normal"][key]:g}'.replace(".", ",")
                inputs[key] = columns[index % 2].number_input(
                    f"{label}  \n:gray[Rentang {low}–{high}]",
                    min_value=minimum, max_value=maximum, value=values.get(key),
                    placeholder=f"Contoh: {hint}", step=0.001, format="%.3f", key=f"{example}-{key}",
                )
        submitted = st.form_submit_button("Jalankan prediksi", type="primary", icon=":material/play_arrow:")
    if not submitted:
        return
    incomplete = sum(value is None or not isfinite(value) for value in inputs.values())
    if incomplete:
        st.error(f"Masih ada {incomplete} input yang belum terisi dengan angka valid. Periksa ketiga tab atau pilih contoh.")
        return
    outside = [FEATURES[key] for key, value in inputs.items()
               if not evaluation["ranges"][key]["min"] <= value <= evaluation["ranges"][key]["max"]]
    if outside:
        st.error("Nilai di luar rentang data latih · " + ", ".join(outside))
        return
    model = load_model()
    sample = pd.DataFrame([inputs], columns=list(FEATURES))
    label = CLASSES[int(model.predict(sample)[0])]
    probabilities = model.predict_proba(sample)[0]
    with st.container(border=True, key="panel_prediction"):
        st.subheader(f"Hasil prediksi · {label}")
        if inputs == values:
            st.write(f"Label asli contoh · {example}")
        scores = []
        for code, probability in zip(model.classes_, probabilities):
            name = CLASSES[int(code)]
            color = COLORS[list(CLASSES).index(code)]
            score = f"{probability:.2%}"
            scores.append(
                f'<div class="ctg-score"><dt>{escape(name)}</dt><dd><span>{score}</span>'
                f'<div class="ctg-score-track" aria-hidden="true">'
                f'<div class="ctg-score-fill" style="width:{score};background:{color}"></div></div>'
                "</dd></div>"
            )
        st.html('<dl class="ctg-scores">' + "".join(scores) + "</dl>")
        st.caption("Skor probabilitas keluaran model belum dikalibrasi.")
        scroll_to_prediction()


def scroll_to_prediction():
    # A fresh iframe runs the scroll even when consecutive submissions yield the same result.
    st.session_state.prediction_scroll = st.session_state.get("prediction_scroll", 0) + 1
    components.html(
        f"""<!-- Prediction {st.session_state.prediction_scroll} -->
        <script>
            const panel = window.frameElement?.closest('.st-key-panel_prediction');
            if (panel) {{
                const view = panel.ownerDocument.defaultView;
                view.requestAnimationFrame(() => {{
                    const heading = panel.querySelector('h3');
                    if (heading) {{
                        heading.tabIndex = -1;
                        heading.focus({{ preventScroll: true }});
                    }}
                    const reduced = view.matchMedia('(prefers-reduced-motion: reduce)').matches;
                    panel.scrollIntoView({{ behavior: reduced ? 'auto' : 'smooth', block: 'start' }});
                }});
            }}
        </script>
        """,
        height=0,
        tab_index=-1,
    )


raw, clean, evaluation, links = load_project()
pages = [
    st.Page(lambda: overview(evaluation, links), title="Ringkasan Proyek", icon=":material/home:", default=True),
    st.Page(lambda: eda(raw, clean), title="Eksplorasi Data (EDA)", icon=":material/insights:", url_path="eda"),
    st.Page(lambda: evaluate(evaluation), title="Evaluasi Model", icon=":material/analytics:", url_path="evaluasi"),
    st.Page(lambda: predict(evaluation), title="Simulasi Klasifikasi", icon=":material/science:", url_path="simulasi"),
]
current_page = st.navigation(pages, position="hidden")
with st.sidebar:
    with st.container(key="ctg_brand"):
        mark, wordmark = st.columns(2, gap="small", vertical_alignment="center")
        mark.image(str(ROOT / "assets" / "logo-ctg.png"), width=42)
        wordmark.html('<div class="ctg-brand-copy"><strong>Analisis CTG</strong><small>Proyek Data Mining</small></div>')
    for page in pages:
        st.page_link(page)
current_page.run()
