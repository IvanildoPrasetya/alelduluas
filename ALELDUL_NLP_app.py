"""ALELDUL — Aplikasi Streamlit UAS PBA 2026/2027.

Prediksi Multilabel + NER untuk review hotel (HoASA). Memuat model yang benar-benar dilatih di notebook:
  models/ALELDUL_best_multilabel_model.joblib  dan  models/ALELDUL_best_NER_model.joblib
Jalankan:  streamlit run ALELDUL_NLP_app.py   (dari folder streamlit/)
"""
import html
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ALELDUL_nlp_utils import ASPECTS, LABELS, consistency_category, ner_predict  # noqa: E402

MODELS = HERE.parent / "models"
MAX_CHARS = 3000
ASPECT_COLORS = {"FACILITY": "#a5d8ff", "CLEANLINESS": "#b2f2bb", "LINEN": "#ffd8a8", "SERVICE": "#d0bfff",
                 "ODOR": "#ffc9c9", "ROOM_CONDITION": "#fff3bf", "BREAKFAST": "#99e9f2"}
EXAMPLES = {
    "— pilih contoh —": "",
    "Campuran aspek": "Kamar bersih dan staff ramah, tapi wifi lambat.",
    "Banyak keluhan": "AC tidak dingin, air panas mati, kamar mandi kotor dan bau. Pelayanan kurang ramah.",
    "Sarapan & linen": "Sarapannya enak dan bervariasi, tetapi handuk kotor dan sprei bau apek.",
    "Di luar taxonomy": "Lokasinya dekat stasiun dan harga promo murah.",
}

st.set_page_config(page_title="ALELDUL HoASA NLP App", page_icon="🏨", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    ml = joblib.load(MODELS / "ALELDUL_best_multilabel_model.joblib")
    ner = joblib.load(MODELS / "ALELDUL_best_NER_model.joblib")
    return ml, ner


def ml_scores(text, ml):
    X = ml["vectorizer"].transform([text])
    clf = ml["classifier"]
    return clf.predict_proba(X)[0] if ml["score_type"] == "prob" else clf.decision_function(X)[0]


def pretty(label):
    asp, pol = label.rsplit("_", 1)
    return f"{asp.replace('_', ' ').title()} ({'positif' if pol == 'POS' else 'negatif'})"


def highlight(text, spans):
    """Highlight span berdasarkan offset karakter; teks di-escape agar aman."""
    out, pos = [], 0
    for s in sorted(spans, key=lambda x: x["start"]):
        assert text[s["start"]:s["end"]] == s["text"], "offset tidak konsisten dengan teks"
        out.append(html.escape(text[pos:s["start"]]))
        color = ASPECT_COLORS[s["label"].rsplit("_", 1)[0]]
        tag = "+" if s["label"].endswith("_POS") else "−"
        out.append(f'<mark style="background:{color};padding:2px 4px;border-radius:4px;color:#111">{html.escape(s["text"])}'
                   f'<sup style="font-size:0.65em;margin-left:3px"><b>{tag} {s["label"].rsplit("_",1)[0]}</b></sup></mark>')
        pos = s["end"]
    out.append(html.escape(text[pos:]))
    return '<div style="line-height:2.1;font-size:1.05rem">' + "".join(out) + "</div>"


def text_input(key):
    ex = st.selectbox("Contoh cepat", list(EXAMPLES), key=f"ex_{key}")
    default = EXAMPLES[ex] or ""
    text = st.text_area("Masukkan review hotel (Bahasa Indonesia)", value=default, height=130, key=f"txt_{key}_{ex}",
                        placeholder="contoh: AC tidak dingin tapi pelayanannya ramah")
    text = (text or "").strip()
    if len(text) > MAX_CHARS:
        st.warning(f"Teks dipotong ke {MAX_CHARS} karakter pertama.")
        text = text[:MAX_CHARS]
    return text


def run_ner(text, ner):
    return ner_predict(text, ner["crf"], ner["feature_level"])


def ner_summary(spans):
    if not spans:
        return "Tidak ada span aspek yang terdeteksi."
    parts = [f"“{s['text']}” → **{pretty(s['label'])}**" for s in spans]
    return "Model menemukan " + str(len(spans)) + " span: " + "; ".join(parts) + "."


def ml_summary(labels):
    if not labels:
        return "Tidak ada label yang melewati threshold — review kemungkinan membahas hal di luar 7 aspek taxonomy atau terlalu umum."
    neg = [pretty(l) for l in labels if l.endswith("_NEG")]
    pos = [pretty(l) for l in labels if l.endswith("_POS")]
    msg = []
    if pos: msg.append("Sisi positif: " + ", ".join(pos))
    if neg: msg.append("Sisi negatif/keluhan: " + ", ".join(neg))
    return ". ".join(msg) + "."


try:
    ML, NER = load_models()
except Exception as exc:  # noqa: BLE001
    st.error(f"Model tidak dapat dimuat dari {MODELS}. Jalankan notebook modeling terlebih dahulu. Detail: {exc}")
    st.stop()

st.title("ALELDUL — Analisis Review Hotel (HoASA)")
st.caption("Multilabel Text Classification + Named Entity Recognition untuk 7 aspek hotel × polaritas POS/NEG | UAS Pemrosesan Bahasa Alami 2026/2027")

menu = st.sidebar.radio("Menu", ["Beranda", "Prediksi Multilabel", "Prediksi NER", "Integrated Analysis"])
st.sidebar.markdown("---")
st.sidebar.caption("Model dilatih pada gold dataset UTS (703 review train). Output adalah prediksi model dan dapat salah; lihat laporan untuk metrik test.")

# ------------------------------------------------------------------ Beranda
if menu == "Beranda":
    st.subheader("Tentang aplikasi")
    st.write("Aplikasi memakai **dua model yang benar-benar dilatih** (bukan aturan/rule-based): (1) klasifikasi multilabel di level review, "
             "(2) NER di level span yang menunjukkan bukti teks tiap aspek.")
    c1, c2 = st.columns(2)
    mc = ML["config"]
    c1.markdown(f"**Model multilabel:** representasi `{mc['rep']}` + `{mc['mk']}` (C={mc['C']}), threshold = {ML['threshold']}")
    c1.metric("Test micro-F1", f"{ML['test_metrics']['micro_F1']:.3f}")
    c1.metric("Test macro-F1", f"{ML['test_metrics']['macro_F1']:.3f}")
    c2.markdown(f"**Model NER:** `{NER['name']}` (fitur `{NER['feature_level']}`, c1={NER['hyperparameters']['c1']}, c2={NER['hyperparameters']['c2']})")
    c2.metric("Test entity F1 (strict)", f"{NER['test_metrics']['strict_F1']:.3f}")
    c2.metric("Test entity F1 (relaxed)", f"{NER['test_metrics']['relaxed_F1']:.3f}")
    st.subheader("Taxonomy (14 label)")
    st.dataframe(pd.DataFrame({"Aspek": ASPECTS, "Label positif": [f"{a}_POS" for a in ASPECTS], "Label negatif": [f"{a}_NEG" for a in ASPECTS]}), hide_index=True)
    st.info("Label sangat langka (`LINEN_POS`, `ODOR_POS`) hampir tidak pernah terprediksi karena hanya 6 dan 3 contoh pada gold dataset.")

# ------------------------------------------------------------------ Multilabel
elif menu == "Prediksi Multilabel":
    st.subheader("Prediksi Multilabel")
    text = text_input("ml")
    is_prob = ML["score_type"] == "prob"
    lo, hi, step = (0.05, 0.95, 0.05) if is_prob else (-1.0, 1.0, 0.05)
    thr = st.slider("Threshold keputusan" + (" (probabilitas)" if is_prob else " (decision function)"), lo, hi, float(ML["threshold"]), step,
                    help="Label diberikan bila skor ≥ threshold. Default = nilai terbaik pada validation set.")
    if st.button("Prediksi", type="primary", key="btn_ml"):
        if not text:
            st.warning("Masukkan teks terlebih dahulu.")
        else:
            S = ml_scores(text, ML)
            labels = [l for l, s in zip(LABELS, S) if s >= thr]
            st.markdown("### Label terprediksi")
            if labels:
                st.success("  ".join(f"`{l}`" for l in labels))
            else:
                st.info("Tidak ada label di atas threshold.")
            df = pd.DataFrame({"label": LABELS, "skor": np.round(S, 4), "terprediksi": [s >= thr for s in S]}).sort_values("skor", ascending=False)
            st.bar_chart(df.set_index("label")["skor"])
            st.dataframe(df, hide_index=True)
            st.markdown("**Interpretasi:** " + ml_summary(labels))
            st.caption(f"Skor = {'probabilitas model' if is_prob else 'jarak ke hyperplane (bukan probabilitas)'}; threshold = {thr}.")

# ------------------------------------------------------------------ NER
elif menu == "Prediksi NER":
    st.subheader("Prediksi NER (span aspek + polaritas)")
    text = text_input("ner")
    if st.button("Ekstrak entity", type="primary", key="btn_ner"):
        if not text:
            st.warning("Masukkan teks terlebih dahulu.")
        else:
            toks, tags, spans = run_ner(text, NER)
            st.markdown("### Teks dengan highlight")
            st.markdown(highlight(text, spans), unsafe_allow_html=True)
            if spans:
                st.dataframe(pd.DataFrame([{"span": s["text"], "label": s["label"], "start": s["start"], "end": s["end"]} for s in spans]), hide_index=True)
            else:
                st.info("Tidak ada entity terdeteksi.")
            st.markdown("**Interpretasi:** " + ner_summary(spans))
            with st.expander("Token dan tag BIO"):
                st.dataframe(pd.DataFrame({"token": toks, "tag": tags}).T)
    st.caption("Warna = aspek; tanda + / − = polaritas. Batas span dapat berbeda dari anotasi manusia (agreement strict antarannotator UTS ≈ 0,46).")

# ------------------------------------------------------------------ Integrated
else:
    st.subheader("Integrated Analysis — Multilabel + NER pada teks yang sama")
    text = text_input("int")
    if st.button("Analisis", type="primary", key="btn_int"):
        if not text:
            st.warning("Masukkan teks terlebih dahulu.")
        else:
            S = ml_scores(text, ML)
            ml_labels = [l for l, s in zip(LABELS, S) if s >= ML["threshold"]]
            toks, tags, spans = run_ner(text, NER)
            ner_labels = sorted({s["label"] for s in spans})
            cat = consistency_category(ml_labels, ner_labels)
            {"konsisten": st.success, "sebagian konsisten": st.warning}.get(cat, st.error)(f"Konsistensi kedua output: **{cat}**")
            c1, c2 = st.columns(2)
            c1.markdown("**Multilabel (level review)**"); c1.write(ml_labels or "—")
            c2.markdown("**NER (level span)**"); c2.markdown(highlight(text, spans), unsafe_allow_html=True)
            rows = []
            for l in LABELS:
                if l in ml_labels or l in ner_labels:
                    ev = "; ".join(s["text"] for s in spans if s["label"] == l) or "— (tidak ada span)"
                    rows.append({"label": l, "Multilabel": "✔" if l in ml_labels else "✘", "NER": "✔" if l in ner_labels else "✘",
                                 "skor multilabel": round(float(S[LABELS.index(l)]), 3), "evidence (span NER)": ev})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            only_ml = sorted(set(ml_labels) - set(ner_labels)); only_ner = sorted(set(ner_labels) - set(ml_labels))
            msg = []
            if only_ml: msg.append("Label hanya dari Multilabel (belum ada bukti span): " + ", ".join(only_ml))
            if only_ner: msg.append("Label hanya dari NER (tidak melewati threshold multilabel): " + ", ".join(only_ner))
            st.markdown("**Ringkasan:** " + (". ".join(msg) if msg else "Kedua model sepakat sepenuhnya pada teks ini.") +
                        " Label yang didukung kedua model lebih dapat dipercaya; label yang hanya muncul di satu output sebaiknya diperiksa manual.")
