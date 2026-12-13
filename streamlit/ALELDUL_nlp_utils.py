"""Utilitas bersama ALELDUL (UAS PBA 2026/2027).

Dipakai oleh notebook multilabel, notebook NER, dan aplikasi Streamlit supaya
tokenisasi, konversi span<->BIO, dan fitur CRF identik antara training dan inference.
"""
import json
import re
from collections import Counter

import numpy as np

SEED = 42

LABELS = [
    "FACILITY_POS", "FACILITY_NEG", "CLEANLINESS_POS", "CLEANLINESS_NEG",
    "LINEN_POS", "LINEN_NEG", "SERVICE_POS", "SERVICE_NEG",
    "ODOR_POS", "ODOR_NEG", "ROOM_CONDITION_POS", "ROOM_CONDITION_NEG",
    "BREAKFAST_POS", "BREAKFAST_NEG",
]
ASPECTS = ["FACILITY", "CLEANLINESS", "LINEN", "SERVICE", "ODOR", "ROOM_CONDITION", "BREAKFAST"]

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NEGATION = {"tidak", "tdk", "ga", "gak", "nggak", "ngga", "kurang", "belum", "bukan", "tak", "gk", "enggak"}


# ----------------------------------------------------------------------------- I/O
def load_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_for_dup(text):
    """Kunci normalisasi untuk deteksi duplikat/leakage antar split."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# ----------------------------------------------------------------------------- split
def make_split(rows, seed=SEED, ratios=(0.70, 0.15, 0.15)):
    """Split 70/15/15 dengan iterative (multilabel) stratification.

    Review tanpa label diberi kolom pseudo 'NONE' agar tersebar ke ketiga split.
    Mengembalikan dict {id: 'train'|'val'|'test'}; deterministik untuk seed yang sama.
    """
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    Y = np.array([[int(l in r["labels"]) for l in LABELS] + [int(len(r["labels"]) == 0)] for r in rows])
    ids = np.array([r["id"] for r in rows])
    X = np.zeros((len(rows), 1))
    # langkah 1: train vs (val+test)
    s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=1 - ratios[0], random_state=seed)
    train_idx, rest_idx = next(s1.split(X, Y))
    # langkah 2: val vs test dari sisa
    s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    v, t = next(s2.split(X[rest_idx], Y[rest_idx]))
    split = {int(i): "train" for i in ids[train_idx]}
    split.update({int(i): "val" for i in ids[rest_idx[v]]})
    split.update({int(i): "test" for i in ids[rest_idx[t]]})
    return split


# ----------------------------------------------------------------------------- tokenisasi & BIO
def tokenize(text):
    """Token = kata (\\w+) atau satu tanda baca. Mengembalikan list (token, start, end)."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def clean_span(text, start, end):
    """Buang spasi/tanda baca di tepi span (aturan guideline 6.1). None bila kosong."""
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return (start, end) if end > start else None


def resolve_overlaps(entities, label_freq):
    """Satu token hanya boleh punya satu label (guideline 6.1).

    Prioritas: span lebih panjang, lalu label lebih langka di korpus, lalu posisi awal.
    Mengembalikan (entities_terpilih, entities_dibuang).
    """
    order = sorted(entities, key=lambda e: (-(e["end"] - e["start"]), label_freq[e["label"]], e["start"]))
    kept, dropped = [], []
    for e in order:
        if any(e["start"] < k["end"] and k["start"] < e["end"] for k in kept):
            dropped.append(e)
        else:
            kept.append(e)
    return sorted(kept, key=lambda e: e["start"]), dropped


def spans_to_bio(text, entities):
    """Konversi span karakter -> tag BIO level token.

    Token dimasukkan ke span bila bertumpang dengan span. Mengembalikan
    (tokens, tags, n_boundary_mismatch) dengan n_boundary_mismatch = jumlah batas span
    yang jatuh di tengah token (untuk verifikasi alignment).
    """
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    mismatch = 0
    for e in sorted(entities, key=lambda x: x["start"]):
        idx = [i for i, (_, s, t) in enumerate(toks) if s < e["end"] and e["start"] < t]
        if not idx:
            mismatch += 1
            continue
        if toks[idx[0]][1] != e["start"] or toks[idx[-1]][2] != e["end"]:
            mismatch += 1
        for n, i in enumerate(idx):
            tags[i] = ("B-" if n == 0 else "I-") + e["label"]
    return [t[0] for t in toks], tags, mismatch


def bio_to_spans(text, tags):
    """Tag BIO (selaras dengan tokenize(text)) -> list span karakter."""
    toks = tokenize(text)
    spans, cur = [], None
    for (tok, s, t), tag in zip(toks, tags):
        if tag == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        prefix, lab = tag.split("-", 1)
        if prefix == "B" or cur is None or cur["label"] != lab:
            if cur:
                spans.append(cur)
            cur = {"label": lab, "start": s, "end": t}
        else:
            cur["end"] = t
    if cur:
        spans.append(cur)
    for sp in spans:
        sp["text"] = text[sp["start"]:sp["end"]]
    return spans


# ----------------------------------------------------------------------------- fitur
def _shape(w):
    return "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)[:6]


def token_features(tokens, i, level="rich"):
    """Fitur token ke-i. level='basic' = fitur lokal; 'rich' = + konteks, klausa, negasi."""
    w = tokens[i]
    lw = w.lower()
    f = {"bias": 1.0, "w": lw, "is_punct": not any(c.isalnum() for c in w)}
    if level == "basic":
        f.update({"suf3": lw[-3:], "pre3": lw[:3], "istitle": w.istitle(), "isdigit": w.isdigit()})
        return f
    f.update({
        "suf2": lw[-2:], "suf3": lw[-3:], "pre2": lw[:2], "pre3": lw[:3],
        "istitle": w.istitle(), "isupper": w.isupper(), "isdigit": w.isdigit(),
        "has_nya": lw.endswith("nya"), "len": min(len(w), 12), "shape": _shape(w),
        "BOS": i == 0, "EOS": i == len(tokens) - 1,
        "is_neg": lw in NEGATION,
    })
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            n = tokens[j].lower()
            f[f"{d}:w"] = n
            f[f"{d}:punct"] = not any(c.isalnum() for c in n)
            f[f"{d}:neg"] = n in NEGATION
        else:
            f[f"{d}:pad"] = True
    if i > 0:
        f["bi-1"] = tokens[i - 1].lower() + "|" + lw
    if i < len(tokens) - 1:
        f["bi+1"] = lw + "|" + tokens[i + 1].lower()
    # posisi dalam klausa (dipisah tanda baca / konjungsi)
    k = i - 1
    while k >= 0 and any(c.isalnum() for c in tokens[k]) and tokens[k].lower() not in {"tapi", "tetapi", "namun", "dan", "tp"}:
        k -= 1
    f["clause_pos"] = min(i - k, 6)
    f["clause_has_neg"] = any(t.lower() in NEGATION for t in tokens[k + 1:min(len(tokens), i + 4)])
    return f


def sent_features(tokens, level="rich"):
    return [token_features(tokens, i, level) for i in range(len(tokens))]


# ----------------------------------------------------------------------------- evaluasi span
def match_spans(gold, pred):
    """Klasifikasi tiap span gold/pred: exact, boundary, label, boundary+label, missed, spurious.

    gold/pred: list dict {start,end,label}. Mengembalikan dict berisi daftar pasangan.
    """
    used_g, used_p = set(), set()
    out = {"exact": [], "boundary": [], "label": [], "boundary_label": [], "missed": [], "spurious": []}
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gold):
            if gi not in used_g and (p["start"], p["end"], p["label"]) == (g["start"], g["end"], g["label"]):
                out["exact"].append((g, p)); used_g.add(gi); used_p.add(pi); break
    cand = []
    for pi, p in enumerate(pred):
        if pi in used_p:
            continue
        for gi, g in enumerate(gold):
            if gi in used_g:
                continue
            ov = min(p["end"], g["end"]) - max(p["start"], g["start"])
            if ov > 0:
                cand.append((ov, pi, gi))
    for ov, pi, gi in sorted(cand, reverse=True):
        if pi in used_p or gi in used_g:
            continue
        p, g = pred[pi], gold[gi]
        same_b = (p["start"], p["end"]) == (g["start"], g["end"])
        kind = "label" if same_b else ("boundary" if p["label"] == g["label"] else "boundary_label")
        out[kind].append((g, p)); used_g.add(gi); used_p.add(pi)
    out["missed"] = [g for gi, g in enumerate(gold) if gi not in used_g]
    out["spurious"] = [p for pi, p in enumerate(pred) if pi not in used_p]
    return out


def relaxed_prf(all_gold, all_pred):
    """Entity-level P/R/F1 'relaxed': label sama dan span bertumpang (satu-ke-satu)."""
    tp = fp = fn = 0
    for gold, pred in zip(all_gold, all_pred):
        m = match_spans(gold, pred)
        t = len(m["exact"]) + len(m["boundary"])
        tp += t
        fp += len(pred) - t
        fn += len(gold) - t
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ----------------------------------------------------------------------------- inference NER
def ner_predict(text, crf, level="rich"):
    """Prediksi span NER untuk satu teks memakai model CRF. Mengembalikan (tokens, tags, spans)."""
    toks = [t for t, _, _ in tokenize(text)]
    if not toks:
        return [], [], []
    tags = crf.predict_single(sent_features(toks, level))
    return toks, list(tags), bio_to_spans(text, tags)


def consistency_category(ml_labels, ner_labels):
    """Bandingkan himpunan label multilabel vs himpunan label dari span NER."""
    a, b = set(ml_labels), set(ner_labels)
    if a == b:
        return "konsisten"
    if not a or not b:
        return "kontradiktif (salah satu kosong)"
    if a & b:
        return "sebagian konsisten"
    return "kontradiktif"
