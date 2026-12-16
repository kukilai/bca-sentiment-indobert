import io
import json
import os
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image
from wordcloud import WordCloud

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ICON_PATH = STATIC_DIR / "icon.png"
LOCAL_ONNX_DIR = BASE_DIR.parent / "model_bca_indobert_onnx"
SAMPLE_CSV_PATH = BASE_DIR / "sampel_demo_bca_mobile.csv"
if not SAMPLE_CSV_PATH.exists():
    SAMPLE_CSV_PATH = BASE_DIR.parent / "sampel_demo_bca_mobile.csv"


def load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_dotenv_file(BASE_DIR / ".env")

DEFAULT_HF_REPO = "yahud9/bca-mobile-indobert-onnx"
MAX_BATCH_ROWS = int(os.environ.get("MAX_BATCH_ROWS", "2000"))

URL_REGEX = re.compile(r"https?://\S+|www\.\S+")
MENTION_REGEX = re.compile(r"@\S+")
REPEAT_CHAR_REGEX = re.compile(r"(.)\1{2,}")

PREFERRED_TEXT_COLUMNS = [
    "ulasan", "review_text", "review", "komentar", "comment",
    "text", "teks", "isi", "content", "kalimat", "tweet",
]

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "nya",
    "ada", "tidak", "yg", "ga", "gak", "gk", "tdk", "aja", "saja", "bisa",
    "saya", "aku", "sudah", "udah", "juga", "tapi", "kalo", "kalau", "mau",
    "jadi", "sama", "lagi", "bgt", "banget", "ya", "buat", "pake", "pakai",
    "sekali", "sangat", "lebih", "masih", "terus", "selalu", "padahal", "karena",
    "karna", "harus", "belum", "malah", "bikin", "cuma", "hanya", "akan", "saat",
    "baru", "kok", "lah", "dong", "nih", "sih", "dalam", "atau", "semua", "tp",
    "dr", "sdh", "udh", "jg", "sy", "dg", "dgn", "utk", "dlm", "pd",
    "sekarang", "skrg", "pas", "biar", "supaya", "agar", "gitu", "gini", "apa",
    "kenapa", "knp", "bukan", "pun", "pernah", "selama", "tiap", "setiap",
}

SVG_BAR_ICON = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
    '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
)
SVG_CHECK_ICON = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>'
)
SVG_ALERT_ICON = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/>'
    '<line x1="9" y1="9" x2="15" y2="15"/></svg>'
)
SVG_INFO_ICON = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
    '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)


def clean_text(text: str) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = URL_REGEX.sub(" ", s)
    s = MENTION_REGEX.sub(" ", s)
    s = re.sub(r"[^a-z0-9.,!?\s]", " ", s)
    s = REPEAT_CHAR_REGEX.sub(r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def escape_html(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def get_config_value(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def detect_default_theme() -> str:
    try:
        t = getattr(st.context, "theme", None)
        if t and getattr(t, "type", None) in ("light", "dark"):
            return str(t.type)
    except Exception:
        pass
    return "light"


def get_theme_palette(dark: bool) -> dict:
    if dark:
        return {
            "page_bg": "#0B1120",
            "header_bg": "#003A70",
            "header_border": "#1D4ED8",
            "header_pill_bg": "#002850",
            "header_pill_border": "#2563EB",
            "card_bg": "#111827",
            "card_alt": "#162033",
            "card_border": "#243044",
            "text": "#F1F5F9",
            "text_sub": "#CBD5E1",
            "muted": "#94A3B8",
            "input_bg": "#0F172A",
            "input_border": "#334155",
            "track_bg": "#1E293B",
            "pos_bg": "#062E25",
            "pos_border": "#047857",
            "pos_text": "#6EE7B7",
            "pos_solid": "#10B981",
            "neg_bg": "#3A1217",
            "neg_border": "#B91C1C",
            "neg_text": "#FCA5A5",
            "neg_solid": "#EF4444",
            "hint_bg": "#0F223D",
            "hint_border": "#1E40AF",
            "hint_text": "#BFDBFE",
            "table_head_bg": "#162033",
            "table_row_hover": "#1B2840",
            "chart_bg": "#111827",
            "chart_text": "#F1F5F9",
            "chart_grid": "#334155",
        }
    return {
        "page_bg": "#F8FAFC",
        "header_bg": "#00529C",
        "header_border": "#003F7A",
        "header_pill_bg": "#003D75",
        "header_pill_border": "#1E6BB8",
        "card_bg": "#FFFFFF",
        "card_alt": "#F1F5F9",
        "card_border": "#E2E8F0",
        "text": "#0F172A",
        "text_sub": "#334155",
        "muted": "#64748B",
        "input_bg": "#FFFFFF",
        "input_border": "#CBD5E1",
        "track_bg": "#E2E8F0",
        "pos_bg": "#ECFDF5",
        "pos_border": "#A7F3D0",
        "pos_text": "#065F46",
        "pos_solid": "#059669",
        "neg_bg": "#FEF2F2",
        "neg_border": "#FECACA",
        "neg_text": "#991B1B",
        "neg_solid": "#DC2626",
        "hint_bg": "#EFF6FF",
        "hint_border": "#BFDBFE",
        "hint_text": "#1E40AF",
        "table_head_bg": "#F8FAFC",
        "table_row_hover": "#F1F5F9",
        "chart_bg": "#FFFFFF",
        "chart_text": "#0F172A",
        "chart_grid": "#CBD5E1",
    }


class PureWordPieceTokenizer:
    def __init__(self, tok_json_path: str):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.unk_id = self.vocab.get("[UNK]", 1)
        self.cls_id = self.vocab.get("[CLS]", 2)
        self.sep_id = self.vocab.get("[SEP]", 3)
        self.pad_id = self.vocab.get("[PAD]", 0)

    def _basic_tokenize(self, text: str) -> list[str]:
        text = text.lower()
        out = []
        buf = []
        for ch in text:
            cat = unicodedata.category(ch)
            if ch.isspace() or cat.startswith("Z"):
                if buf:
                    out.append("".join(buf))
                    buf = []
            elif cat.startswith("P") or (not ch.isalnum()):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def encode_ids(self, text: str, max_length: int = 128) -> list[int]:
        ids = [self.cls_id]
        for word in self._basic_tokenize(text):
            if word in self.vocab:
                ids.append(self.vocab[word])
                continue
            sub_ids = []
            start = 0
            bad = False
            while start < len(word):
                end = len(word)
                found = None
                while start < end:
                    substr = word[start:end] if start == 0 else "##" + word[start:end]
                    if substr in self.vocab:
                        found = self.vocab[substr]
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                sub_ids.append(found)
                start = end
            if bad:
                ids.append(self.unk_id)
            else:
                ids.extend(sub_ids)
        if len(ids) > max_length - 1:
            ids = ids[: max_length - 1]
        ids.append(self.sep_id)
        return ids


@st.cache_resource(show_spinner="Memuat model Transformer IndoBERT (ONNX)...")
def load_onnx_model():
    local_model = LOCAL_ONNX_DIR / "model_quantized.onnx"
    local_tok = LOCAL_ONNX_DIR / "tokenizer.json"
    local_info = LOCAL_ONNX_DIR / "model_info.json"

    if local_model.exists() and local_tok.exists():
        model_path = str(local_model)
        tok_path = str(local_tok)
        info_path = str(local_info) if local_info.exists() else None
        source_label = "Lokal (ONNX INT8)"
    else:
        repo_id = get_config_value("HF_MODEL_REPO", DEFAULT_HF_REPO)
        hf_token = get_config_value("HF_TOKEN", "") or None
        if not repo_id or repo_id.startswith("USERNAME_ANDA/"):
            raise RuntimeError(
                "Repo Hugging Face belum diatur. Atur HF_MODEL_REPO pada .env, Streamlit Secrets, "
                "atau ubah DEFAULT_HF_REPO di streamlit_app.py."
            )
        model_path = hf_hub_download(repo_id=repo_id, filename="model_quantized.onnx", token=hf_token)
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", token=hf_token)
        try:
            info_path = hf_hub_download(repo_id=repo_id, filename="model_info.json", token=hf_token)
        except Exception:
            info_path = None
        source_label = f"Hugging Face ({repo_id})"

    tokenizer = PureWordPieceTokenizer(tok_path)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    model_info = {
        "dataset_total": 175030,
        "test_accuracy": 91.94,
        "test_f1": 91.94,
    }
    if info_path and os.path.exists(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            model_info.update(json.load(f))

    return sess, tokenizer, model_info, source_label


def predict_batch_onnx(sess, tokenizer, cleaned_texts: list[str], batch_size: int = 32, max_length: int = 128) -> list[dict]:
    results = []
    for start in range(0, len(cleaned_texts), batch_size):
        chunk = cleaned_texts[start : start + batch_size]
        batch_ids = [tokenizer.encode_ids(t, max_length=max_length) for t in chunk]
        batch_masks = [[1] * len(ids) for ids in batch_ids]

        max_len = max(len(x) for x in batch_ids)
        pad_id = tokenizer.pad_id
        input_ids = np.array([x + [pad_id] * (max_len - len(x)) for x in batch_ids], dtype=np.int64)
        attention_mask = np.array([m + [0] * (max_len - len(m)) for m in batch_masks], dtype=np.int64)

        logits = sess.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs_batch = (exps / np.sum(exps, axis=-1, keepdims=True)) * 100.0

        for probs in probs_batch:
            prob_neg = float(probs[0])
            prob_pos = float(probs[1])
            if prob_pos >= prob_neg:
                results.append(
                    {
                        "sentiment": "Positif",
                        "label_raw": "positive",
                        "confidence": round(prob_pos, 2),
                        "prob_positive": round(prob_pos, 2),
                        "prob_negative": round(prob_neg, 2),
                    }
                )
            else:
                results.append(
                    {
                        "sentiment": "Negatif",
                        "label_raw": "negative",
                        "confidence": round(prob_neg, 2),
                        "prob_positive": round(prob_pos, 2),
                        "prob_negative": round(prob_neg, 2),
                    }
                )
    return results


def detect_text_column(df: pd.DataFrame) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for pref in PREFERRED_TEXT_COLUMNS:
        if pref in lower_map:
            return lower_map[pref]
    best_col, best_len = None, 0.0
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        avg_len = df[c].dropna().astype(str).str.strip().str.len().mean()
        if pd.notna(avg_len) and avg_len > best_len:
            best_len = float(avg_len)
            best_col = c
    return best_col


def make_sentiment_chart(pos_count: int, neg_count: int, pal: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor=pal["chart_bg"])
    labels = ["Positif", "Negatif"]
    counts = [pos_count, neg_count]
    colors = [pal["pos_solid"], pal["neg_solid"]]

    ax1.set_facecolor(pal["chart_bg"])
    ax2.set_facecolor(pal["chart_bg"])

    if pos_count + neg_count > 0:
        _, _, autotexts = ax1.pie(
            counts,
            labels=[f"{l}\n({c:,})" for l, c in zip(labels, counts)],
            colors=colors,
            autopct=lambda pct: f"{pct:.1f}%" if pct > 0 else "",
            startangle=90,
            pctdistance=0.76,
            wedgeprops=dict(width=0.40, edgecolor=pal["chart_bg"], linewidth=2),
            textprops=dict(fontsize=10, color=pal["chart_text"], fontweight="bold"),
        )
        for at in autotexts:
            at.set_color("white")
            at.set_fontsize(10)
            at.set_fontweight("bold")
    ax1.set_title("Proporsi Sentimen (%)", fontsize=12, fontweight="bold", color=pal["chart_text"], pad=12)

    bars = ax2.bar(labels, counts, color=colors, width=0.48)
    ax2.set_title("Jumlah Ulasan per Sentimen", fontsize=12, fontweight="bold", color=pal["chart_text"], pad=12)
    ax2.set_ylabel("Jumlah Ulasan", fontsize=10, color=pal["muted"])
    ax2.set_ylim(0, max(counts + [1]) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=pal["chart_grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(pal["chart_grid"])
    ax2.spines["bottom"].set_color(pal["chart_grid"])
    ax2.tick_params(colors=pal["chart_text"])

    for bar in bars:
        h = bar.get_height()
        ax2.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=pal["chart_text"],
        )
    plt.tight_layout(w_pad=3.0)
    return fig


def make_wordcloud_fig(texts: list[str], colormap: str, bg_color: str):
    words = []
    for t in texts:
        for w in re.findall(r"[a-z]{3,}", t.lower()):
            if w not in STOPWORDS_ID:
                words.append(w)
    if not words:
        return None
    wc = WordCloud(
        width=760,
        height=420,
        background_color=bg_color,
        colormap=colormap,
        max_words=80,
        collocations=False,
        prefer_horizontal=0.85,
    ).generate(" ".join(words))
    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor=bg_color)
    ax.set_facecolor(bg_color)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    return fig


def render_history_section(history_items: list[dict]) -> None:
    pos_total = sum(1 for item in history_items if item["label_raw"] == "positive")
    neg_total = len(history_items) - pos_total

    rows_html = []
    for item in history_items:
        is_pos = item["label_raw"] == "positive"
        cls = "pos" if is_pos else "neg"
        ulasan_safe = escape_html(item["text"])
        if len(ulasan_safe) > 100:
            ulasan_safe = ulasan_safe[:100] + "..."
        rows_html.append(
            f"""
            <tr class="hist-row {cls}">
              <td class="hist-text-cell">
                <span class="hist-accent {cls}"></span>
                <span class="hist-ulasan">{ulasan_safe}</span>
              </td>
              <td>
                <span class="hist-badge {cls}"><span class="hist-dot {cls}"></span>{item['sentiment']}</span>
              </td>
              <td>
                <div class="hist-bar-wrap">
                  <div class="hist-split-track">
                    <div class="hist-split-pos" style="width: {item['prob_positive']:.2f}%;"></div>
                    <div class="hist-split-neg" style="width: {item['prob_negative']:.2f}%;"></div>
                  </div>
                  <div class="hist-bar-nums">
                    <span class="num-pos">Pos {item['prob_positive']:.1f}%</span>
                    <span class="num-neg">Neg {item['prob_negative']:.1f}%</span>
                  </div>
                </div>
              </td>
              <td class="hist-conf"><strong>{item['confidence']:.2f}%</strong></td>
              <td class="hist-time">{escape_html(item['time'])}</td>
            </tr>
            """
        )

    st.html(
        f"""
        <div class="hist-card">
          <div class="hist-header">
            <div>
              <div class="hist-title">Riwayat Prediksi Sesi Ini</div>
              <div class="hist-sub">Menampilkan {len(history_items)} analisis terbaru beserta indikator sentimen &amp; proporsi probabilitas.</div>
            </div>
            <div class="hist-counters">
              <span class="hist-pill pos"><span class="hist-dot pos"></span>Positif: {pos_total}</span>
              <span class="hist-pill neg"><span class="hist-dot neg"></span>Negatif: {neg_total}</span>
            </div>
          </div>
          <div class="hist-table-wrap">
            <table class="hist-table">
              <thead>
                <tr>
                  <th style="min-width: 220px;">Ulasan</th>
                  <th style="width: 112px;">Sentimen</th>
                  <th style="width: 170px;">Distribusi Probabilitas</th>
                  <th style="width: 96px;">Keyakinan</th>
                  <th style="width: 80px;">Waktu</th>
                </tr>
              </thead>
              <tbody>
                {"".join(rows_html)}
              </tbody>
            </table>
          </div>
        </div>
        """
    )


def render_batch_preview(df_show: pd.DataFrame, text_col: str, total_all: int) -> None:
    pos_total = int((df_show["sentimen_prediksi"] == "Positif").sum())
    neg_total = int((df_show["sentimen_prediksi"] == "Negatif").sum())
    preview_limit = 100
    df_slice = df_show.head(preview_limit)

    rows_html = []
    for idx_num, (_, row) in enumerate(df_slice.iterrows(), start=1):
        sent = str(row["sentimen_prediksi"])
        if sent == "Positif":
            cls = "pos"
        elif sent == "Negatif":
            cls = "neg"
        else:
            cls = "neu"

        raw_txt = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
        ulasan_safe = escape_html(raw_txt or "(kosong)")
        if len(ulasan_safe) > 130:
            ulasan_safe = ulasan_safe[:130] + "..."

        conf = row["confidence_score (%)"]
        p_pos = row["prob_positif (%)"]
        p_neg = row["prob_negatif (%)"]

        if pd.notna(conf) and pd.notna(p_pos) and pd.notna(p_neg):
            prob_cell = (
                f'<div class="hist-bar-wrap">'
                f'<div class="hist-split-track">'
                f'<div class="hist-split-pos" style="width: {float(p_pos):.2f}%;"></div>'
                f'<div class="hist-split-neg" style="width: {float(p_neg):.2f}%;"></div>'
                f'</div>'
                f'<div class="hist-bar-nums">'
                f'<span class="num-pos">Pos {float(p_pos):.1f}%</span>'
                f'<span class="num-neg">Neg {float(p_neg):.1f}%</span>'
                f'</div></div>'
            )
            conf_str = f"<strong>{float(conf):.2f}%</strong>"
        else:
            prob_cell = '<span class="hist-time">—</span>'
            conf_str = '<span class="hist-time">—</span>'

        rows_html.append(
            f"""
            <tr class="hist-row {cls}">
              <td class="hist-time">{idx_num}</td>
              <td class="hist-text-cell">
                <span class="hist-accent {cls}"></span>
                <span class="hist-ulasan">{ulasan_safe}</span>
              </td>
              <td>
                <span class="hist-badge {cls}"><span class="hist-dot {cls}"></span>{escape_html(sent)}</span>
              </td>
              <td>{prob_cell}</td>
              <td class="hist-conf">{conf_str}</td>
            </tr>
            """
        )

    if not rows_html:
        rows_html.append(
            '<tr><td colspan="5" style="text-align:center;padding:22px;opacity:0.7;">'
            "Tidak ada ulasan pada filter ini.</td></tr>"
        )

    shown_note = (
        f"Menampilkan {len(df_slice):,} dari {len(df_show):,} baris terfilter (total {total_all:,} baris)."
        if len(df_show) > preview_limit
        else f"Menampilkan {len(df_show):,} dari {total_all:,} ulasan hasil prediksi batch."
    )

    st.html(
        f"""
        <div class="hist-card">
          <div class="hist-header">
            <div>
              <div class="hist-title">Pratinjau Hasil Prediksi</div>
              <div class="hist-sub">{shown_note}</div>
            </div>
            <div class="hist-counters">
              <span class="hist-pill pos"><span class="hist-dot pos"></span>Positif: {pos_total:,}</span>
              <span class="hist-pill neg"><span class="hist-dot neg"></span>Negatif: {neg_total:,}</span>
            </div>
          </div>
          <div class="hist-table-wrap batch-scroll">
            <table class="hist-table">
              <thead>
                <tr>
                  <th style="width: 54px;">No</th>
                  <th style="min-width: 240px;">Ulasan</th>
                  <th style="width: 118px;">Sentimen</th>
                  <th style="width: 175px;">Distribusi Probabilitas</th>
                  <th style="width: 100px;">Keyakinan</th>
                </tr>
              </thead>
              <tbody>
                {"".join(rows_html)}
              </tbody>
            </table>
          </div>
        </div>
        """
    )


page_icon_img = Image.open(ICON_PATH) if ICON_PATH.exists() else None
st.set_page_config(
    page_title="Analisis Sentimen BCA Mobile — IndoBERT",
    page_icon=page_icon_img,
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = detect_default_theme()

is_dark = st.session_state.theme_mode == "dark"
pal = get_theme_palette(is_dark)

st.html(
    f"""
    <meta property="og:type" content="website" />
    <meta property="og:title" content="Analisis Sentimen Ulasan BCA Mobile — IndoBERT" />
    <meta property="og:description" content="Klasifikasi sentimen Positif & Negatif berbasis Transformer IndoBERT dengan Confidence Score, Batch CSV/Excel, dan Dashboard Visualisasi." />
    <meta property="og:image" content="./app/static/og_thumbnail.png" />
    <meta name="twitter:card" content="summary_large_image" />
    <style>
      .stApp,
      [data-testid="stAppViewContainer"],
      [data-testid="stHeader"] {{
        background-color: {pal['page_bg']} !important;
        color: {pal['text']} !important;
      }}
      [data-testid="stMainBlockContainer"] {{
        max-width: 1160px;
        padding-top: 4.2rem !important;
        padding-bottom: 3rem;
      }}
      .stApp h1, .stApp h2, .stApp h3, .stApp h4,
      .stApp label, .stApp p, .stApp [data-testid="stMarkdownContainer"] {{
        color: {pal['text']};
      }}
      .stApp [data-testid="stCaptionContainer"],
      .stApp [data-testid="stCaptionContainer"] p {{
        color: {pal['muted']} !important;
      }}
      .stApp textarea,
      .stApp input[type="text"] {{
        background-color: {pal['input_bg']} !important;
        color: {pal['text']} !important;
        border: 1px solid {pal['input_border']} !important;
      }}
      .stApp textarea::placeholder {{
        color: {pal['muted']} !important;
      }}
      .stApp [data-testid="stBaseButton-primary"] {{
        background-color: #00529C !important;
        border: 1px solid #003F7A !important;
        color: #FFFFFF !important;
      }}
      .stApp [data-testid="stBaseButton-primary"]:hover {{
        background-color: #003F7A !important;
        border-color: #002F5C !important;
      }}
      .stApp [data-testid="stBaseButton-primary"] *,
      .stApp [data-testid="stBaseButton-primary"] p,
      .stApp [data-testid="stBaseButton-primary"] span {{
        color: #FFFFFF !important;
      }}
      .stApp [data-testid="stBaseButton-secondary"] {{
        background-color: {pal['card_bg']} !important;
        color: {pal['text']} !important;
        border: 1px solid {pal['card_border']} !important;
      }}
      .stApp [data-testid="stBaseButton-secondary"]:hover {{
        border-color: #00529C !important;
        background-color: {pal['card_alt']} !important;
      }}
      .stApp [data-testid="stFileUploaderDropzone"] {{
        background-color: {pal['card_bg']} !important;
        border: 1px dashed {pal['input_border']} !important;
        color: {pal['text']} !important;
      }}
      .stApp [data-testid="stFileUploaderDropzoneInstructions"] span,
      .stApp [data-testid="stFileUploaderDropzoneInstructions"] small {{
        color: {pal['text_sub']} !important;
      }}
      .stApp [data-baseweb="select"] > div {{
        background-color: {pal['input_bg']} !important;
        border-color: {pal['input_border']} !important;
        color: {pal['text']} !important;
      }}
      .stApp [data-baseweb="select"] > div > div,
      .stApp [data-baseweb="select"] span,
      .stApp [data-baseweb="select"] svg {{
        background-color: transparent !important;
        color: {pal['text']} !important;
        fill: {pal['text']} !important;
      }}
      .stApp [data-testid="stFileUploaderFile"],
      .stApp [data-testid="stFileUploaderFile"] > div {{
        background-color: {pal['card_alt']} !important;
        border-radius: 8px;
      }}
      .stApp [data-testid="stFileUploaderFile"] {{
        border: 1px solid {pal['card_border']} !important;
        padding: 4px 10px !important;
      }}
      .stApp [data-testid="stFileUploaderFile"] *,
      .stApp [data-testid="stFileUploaderFile"] svg {{
        color: {pal['text']} !important;
        fill: {pal['text']} !important;
      }}
      .stApp [data-testid="stAlert"] {{
        background-color: {pal['card_alt']} !important;
        border: 1px solid {pal['card_border']} !important;
        color: {pal['text']} !important;
      }}
      .stApp [data-testid="stAlert"] *,
      .stApp [data-testid="stAlert"] p {{
        color: {pal['text']} !important;
      }}
      .batch-done-banner {{
        display: flex;
        align-items: center;
        gap: 10px;
        background-color: {pal['pos_bg']};
        border: 1px solid {pal['pos_border']};
        color: {pal['pos_text']};
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 14px;
      }}
      .stApp button[role="tab"] {{
        color: {pal['muted']} !important;
      }}
      .stApp button[role="tab"][aria-selected="true"] {{
        color: {pal['text']} !important;
      }}
      button[role="tab"]:focus,
      button[role="tab"]:focus-visible {{
        outline: none !important;
        box-shadow: none !important;
      }}
      .app-header {{
        background-color: {pal['header_bg']};
        border: 1px solid {pal['header_border']};
        border-radius: 14px;
        padding: 24px 28px;
        color: #FFFFFF;
        margin-bottom: 16px;
      }}
      .header-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
      }}
      .header-brand {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #DBEAFE;
      }}
      .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background-color: {pal['header_pill_bg']};
        color: #FFFFFF;
        border: 1px solid {pal['header_pill_border']};
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
      }}
      .status-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981;
        display: inline-block;
        flex-shrink: 0;
      }}
      .status-dot.err {{
        background-color: #EF4444;
      }}
      .app-header h1 {{
        margin: 0 0 6px 0;
        font-size: clamp(1.4rem, 2.6vw, 2rem);
        font-weight: 800;
        color: #FFFFFF !important;
        line-height: 1.2;
      }}
      .app-header p {{
        margin: 0;
        color: #E2E8F0 !important;
        font-size: 0.94rem;
        max-width: 780px;
        line-height: 1.5;
      }}
      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 18px;
      }}
      .kpi-card {{
        background-color: {pal['card_bg']};
        border: 1px solid {pal['card_border']};
        border-radius: 12px;
        padding: 14px 16px;
        min-width: 0;
      }}
      .kpi-card.pos {{
        background-color: {pal['pos_bg']};
        border-color: {pal['pos_border']};
      }}
      .kpi-card.neg {{
        background-color: {pal['neg_bg']};
        border-color: {pal['neg_border']};
      }}
      .kpi-label {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {pal['muted']};
        margin-bottom: 4px;
      }}
      .kpi-val {{
        font-size: clamp(1rem, 1.5vw, 1.25rem);
        font-weight: 800;
        color: {pal['text']};
        line-height: 1.25;
        word-break: break-word;
      }}
      .kpi-card.pos .kpi-val {{ color: {pal['pos_text']}; }}
      .kpi-card.neg .kpi-val {{ color: {pal['neg_text']}; }}
      .result-banner {{
        border-radius: 12px;
        padding: 18px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        margin-bottom: 14px;
      }}
      .result-banner.pos {{
        background-color: {pal['pos_bg']};
        border: 1.5px solid {pal['pos_border']};
        color: {pal['pos_text']};
      }}
      .result-banner.neg {{
        background-color: {pal['neg_bg']};
        border: 1.5px solid {pal['neg_border']};
        color: {pal['neg_text']};
      }}
      .banner-left {{
        display: flex;
        align-items: center;
        gap: 12px;
      }}
      .banner-cap {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 700;
        opacity: 0.85;
      }}
      .banner-big {{
        font-size: clamp(1.3rem, 2.2vw, 1.65rem);
        font-weight: 800;
        line-height: 1.15;
      }}
      .banner-right {{
        text-align: right;
      }}
      .prob-card {{
        background-color: {pal['card_bg']};
        border: 1px solid {pal['card_border']};
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
      }}
      .prob-row {{
        margin-bottom: 14px;
      }}
      .prob-row:last-child {{
        margin-bottom: 0;
      }}
      .prob-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.88rem;
        font-weight: 600;
        color: {pal['text']};
        margin-bottom: 6px;
      }}
      .prob-track {{
        width: 100%;
        height: 10px;
        background-color: {pal['track_bg']};
        border-radius: 999px;
        overflow: hidden;
      }}
      .prob-fill-pos {{
        height: 100%;
        background-color: {pal['pos_solid']};
        border-radius: 999px;
      }}
      .prob-fill-neg {{
        height: 100%;
        background-color: {pal['neg_solid']};
        border-radius: 999px;
      }}
      .meta-caption {{
        font-size: 0.82rem;
        color: {pal['text_sub']};
        background-color: {pal['card_alt']};
        border: 1px solid {pal['card_border']};
        border-radius: 8px;
        padding: 10px 12px;
        line-height: 1.45;
        word-break: break-word;
      }}
      .empty-hint {{
        display: flex;
        align-items: flex-start;
        gap: 10px;
        background-color: {pal['hint_bg']};
        border: 1px solid {pal['hint_border']};
        color: {pal['hint_text']};
        border-radius: 10px;
        padding: 14px 16px;
        font-size: 0.9rem;
        line-height: 1.5;
      }}
      .hist-card {{
        background-color: {pal['card_bg']};
        border: 1px solid {pal['card_border']};
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 8px;
      }}
      .hist-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 14px;
      }}
      .hist-title {{
        font-size: 1.05rem;
        font-weight: 800;
        color: {pal['text']};
      }}
      .hist-sub {{
        font-size: 0.82rem;
        color: {pal['muted']};
        margin-top: 2px;
      }}
      .hist-counters {{
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
      }}
      .hist-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid transparent;
      }}
      .hist-pill.pos {{
        background-color: {pal['pos_bg']};
        border-color: {pal['pos_border']};
        color: {pal['pos_text']};
      }}
      .hist-pill.neg {{
        background-color: {pal['neg_bg']};
        border-color: {pal['neg_border']};
        color: {pal['neg_text']};
      }}
      .hist-table-wrap {{
        overflow-x: auto;
        border: 1px solid {pal['card_border']};
        border-radius: 10px;
      }}
      .hist-table-wrap.batch-scroll {{
        max-height: 440px;
        overflow-y: auto;
      }}
      .hist-table-wrap.batch-scroll thead th {{
        position: sticky;
        top: 0;
        z-index: 2;
      }}
      .hist-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        min-width: 620px;
      }}
      .hist-table th {{
        text-align: left;
        padding: 10px 12px;
        background-color: {pal['table_head_bg']};
        color: {pal['muted']};
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 700;
        border-bottom: 1px solid {pal['card_border']};
      }}
      .hist-table td {{
        padding: 11px 12px;
        color: {pal['text']};
        border-bottom: 1px solid {pal['card_border']};
        vertical-align: middle;
      }}
      .hist-table tbody tr:last-child td {{
        border-bottom: none;
      }}
      .hist-table tbody tr:hover {{
        background-color: {pal['table_row_hover']};
      }}
      .hist-text-cell {{
        display: flex;
        align-items: center;
        gap: 10px;
      }}
      .hist-accent {{
        width: 4px;
        min-height: 26px;
        border-radius: 999px;
        flex-shrink: 0;
      }}
      .hist-accent.pos {{ background-color: {pal['pos_solid']}; }}
      .hist-accent.neg {{ background-color: {pal['neg_solid']}; }}
      .hist-accent.neu {{ background-color: {pal['muted']}; }}
      .hist-ulasan {{
        line-height: 1.4;
        color: {pal['text']};
      }}
      .hist-badge {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid transparent;
        white-space: nowrap;
      }}
      .hist-badge.pos {{
        background-color: {pal['pos_bg']};
        border-color: {pal['pos_border']};
        color: {pal['pos_text']};
      }}
      .hist-badge.neg {{
        background-color: {pal['neg_bg']};
        border-color: {pal['neg_border']};
        color: {pal['neg_text']};
      }}
      .hist-badge.neu {{
        background-color: {pal['card_alt']};
        border-color: {pal['card_border']};
        color: {pal['muted']};
      }}
      .hist-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
      }}
      .hist-dot.pos {{ background-color: {pal['pos_solid']}; }}
      .hist-dot.neg {{ background-color: {pal['neg_solid']}; }}
      .hist-dot.neu {{ background-color: {pal['muted']}; }}
      .hist-bar-wrap {{
        display: flex;
        flex-direction: column;
        gap: 4px;
      }}
      .hist-split-track {{
        display: flex;
        width: 100%;
        height: 7px;
        border-radius: 999px;
        overflow: hidden;
        background-color: {pal['track_bg']};
      }}
      .hist-split-pos {{ background-color: {pal['pos_solid']}; height: 100%; }}
      .hist-split-neg {{ background-color: {pal['neg_solid']}; height: 100%; }}
      .hist-bar-nums {{
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
      }}
      .num-pos {{ color: {pal['pos_solid']}; }}
      .num-neg {{ color: {pal['neg_solid']}; }}
      .hist-conf {{
        font-variant-numeric: tabular-nums;
        color: {pal['text']};
      }}
      .hist-time {{
        font-size: 0.8rem;
        color: {pal['muted']};
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
      }}
      @media (max-width: 1024px) {{
        .banner-right {{
          text-align: left;
        }}
      }}
      @media (max-width: 900px) {{
        .kpi-grid {{
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
      }}
      @media (max-width: 600px) {{
        [data-testid="stMainBlockContainer"] {{
          padding-left: 0.9rem;
          padding-right: 0.9rem;
          padding-top: 3.8rem !important;
        }}
        .app-header {{
          padding: 18px 16px;
        }}
        .kpi-grid {{
          grid-template-columns: 1fr;
        }}
        .hist-card {{
          padding: 14px;
        }}
      }}
    </style>
    """
)

try:
    sess, tokenizer, model_info, source_label = load_onnx_model()
    model_ready = True
    model_err = None
except Exception as exc:
    sess = tokenizer = None
    model_info = {"dataset_total": 175030, "test_accuracy": 91.94, "test_f1": 91.94}
    source_label = "Belum Dimuat"
    model_ready = False
    model_err = str(exc)

top_spacer, top_theme_col = st.columns([5.2, 1.3])
with top_theme_col:
    toggle_label = "Mode Terang" if is_dark else "Mode Gelap"
    toggle_icon = ":material/light_mode:" if is_dark else ":material/dark_mode:"
    if st.button(toggle_label, icon=toggle_icon, use_container_width=True):
        st.session_state.theme_mode = "light" if is_dark else "dark"
        st.rerun()

dot_cls = "status-dot" if model_ready else "status-dot err"
status_txt = f"Aktif — {escape_html(source_label)}" if model_ready else "Model Belum Terhubung"

st.html(
    f"""
    <div class="app-header">
      <div class="header-top">
        <span class="header-brand">{SVG_BAR_ICON} Informatika Sosial &bull; IndoBERT ONNX</span>
        <span class="status-pill"><span class="{dot_cls}"></span>{status_txt}</span>
      </div>
      <h1>Analisis Sentimen Ulasan BCA Mobile</h1>
      <p>Klasifikasi sentimen otomatis (<strong>Positif / Negatif</strong>) berbasis Transformer IndoBERT
      dengan <em>Confidence Score</em>, <em>Batch Prediction</em> (CSV/Excel), dan <em>Dashboard Visualisasi Otomatis</em>.</p>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Arsitektur Model</div>
        <div class="kpi-val">IndoBERT Base P1</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Dataset Seimbang</div>
        <div class="kpi-val">{int(model_info.get('dataset_total', 175030)):,} Ulasan</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Akurasi Test</div>
        <div class="kpi-val">{model_info.get('test_accuracy', 91.94)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">F1-Score Test</div>
        <div class="kpi-val">{model_info.get('test_f1', 91.94)}%</div>
      </div>
    </div>
    """
)

if not model_ready:
    st.error(f"Model belum siap dimuat: {model_err}")
    st.stop()

if "single_history" not in st.session_state:
    st.session_state.single_history = []
if "review_input_val" not in st.session_state:
    st.session_state.review_input_val = ""
if "last_single_result" not in st.session_state:
    st.session_state.last_single_result = None

tab1, tab2 = st.tabs([
    ":material/search: Prediksi Teks Tunggal",
    ":material/bar_chart: Batch Prediction & Dashboard",
])

with tab1:
    col_in, col_out = st.columns([1.05, 0.95], gap="large")

    with col_in:
        st.subheader("Masukkan Teks Ulasan")
        st.caption("Pilih contoh cepat atau ketik ulasan Anda sendiri:")

        ex_cols = st.columns(2)
        examples = [
            ("Cepat & Praktis", ":material/thumb_up:", "Aplikasi BCA mobile sangat membantu transaksi sehari-hari, transfer cepat, praktis dan aman sekali!"),
            ("Lampu Merah", ":material/thumb_down:", "Setelah update malah sering lampu merah terus, gagal transfer padahal sinyal wifi lancar jaya. Sangat mengecewakan!"),
            ("Fitur QRIS", ":material/thumb_up:", "Sudah bertahun-tahun pakai m-BCA, fitur QRIS dan tarik tunai tanpa kartu sangat mempermudah aktivitas."),
            ("Verifikasi Gagal", ":material/thumb_down:", "Verifikasi wajah selalu gagal terus padahal ruangan terang, bikin susah mau transaksi darurat."),
        ]
        for idx, (lbl, ic, txt) in enumerate(examples):
            if ex_cols[idx % 2].button(lbl, key=f"ex_{idx}", icon=ic, use_container_width=True):
                st.session_state.review_input_val = txt

        user_text = st.text_area(
            "Teks ulasan BCA Mobile:",
            value=st.session_state.review_input_val,
            height=150,
            max_chars=2000,
            placeholder="Ketik atau tempel ulasan pengguna BCA Mobile di sini...",
        )
        st.session_state.review_input_val = user_text

        btn_predict = st.button(
            "Analisis Sentimen",
            type="primary",
            icon=":material/analytics:",
            use_container_width=True,
        )

    with col_out:
        st.subheader("Hasil Prediksi & Confidence Score")
        if btn_predict:
            if not user_text or not user_text.strip():
                st.error("Kolom teks ulasan tidak boleh kosong. Silakan masukkan ulasan terlebih dahulu.")
            else:
                cleaned = clean_text(user_text)
                if len(cleaned) < 2 or not any(ch.isalpha() for ch in cleaned):
                    st.error("Teks ulasan terlalu pendek atau tidak mengandung kata yang valid.")
                else:
                    t0 = time.perf_counter()
                    res = predict_batch_onnx(sess, tokenizer, [cleaned], batch_size=1)[0]
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    st.session_state.last_single_result = {
                        **res,
                        "cleaned": cleaned,
                        "elapsed_ms": elapsed_ms,
                    }
                    st.session_state.single_history.insert(
                        0,
                        {
                            "text": user_text.strip(),
                            "sentiment": res["sentiment"],
                            "label_raw": res["label_raw"],
                            "prob_positive": res["prob_positive"],
                            "prob_negative": res["prob_negative"],
                            "confidence": res["confidence"],
                            "time": datetime.now().strftime("%H:%M:%S"),
                        },
                    )
                    st.session_state.single_history = st.session_state.single_history[:10]

        active_res = st.session_state.last_single_result
        if active_res is not None:
            is_pos = active_res["label_raw"] == "positive"
            b_cls = "pos" if is_pos else "neg"
            b_icon = SVG_CHECK_ICON if is_pos else SVG_ALERT_ICON

            st.html(
                f"""
                <div class="result-banner {b_cls}">
                  <div class="banner-left">
                    {b_icon}
                    <div>
                      <div class="banner-cap">Prediksi Sentimen</div>
                      <div class="banner-big">{active_res['sentiment'].upper()}</div>
                    </div>
                  </div>
                  <div class="banner-right">
                    <div class="banner-cap">Tingkat Keyakinan</div>
                    <div class="banner-big">{active_res['confidence']:.2f}%</div>
                  </div>
                </div>
                <div class="prob-card">
                  <div class="prob-row">
                    <div class="prob-head">
                      <span>Positif (Bintang 5)</span>
                      <span>{active_res['prob_positive']:.2f}%</span>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill-pos" style="width: {active_res['prob_positive']:.2f}%;"></div>
                    </div>
                  </div>
                  <div class="prob-row">
                    <div class="prob-head">
                      <span>Negatif (Bintang 1)</span>
                      <span>{active_res['prob_negative']:.2f}%</span>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill-neg" style="width: {active_res['prob_negative']:.2f}%;"></div>
                    </div>
                  </div>
                </div>
                <div class="meta-caption">
                  <strong>Waktu inferensi:</strong> {active_res['elapsed_ms']:.1f} ms &bull;
                  <strong>Teks bersih:</strong> {escape_html(active_res['cleaned'])}
                </div>
                """
            )
        else:
            st.html(
                f"""
                <div class="empty-hint">
                  {SVG_INFO_ICON}
                  <div>Ketik ulasan di sebelah kiri atau pilih salah satu contoh cepat, lalu klik <strong>Analisis Sentimen</strong> untuk melihat prediksi dan probabilitas tiap kelas.</div>
                </div>
                """
            )

    if st.session_state.single_history:
        st.divider()
        render_history_section(st.session_state.single_history)
        if st.button("Hapus Riwayat", icon=":material/delete_outline:"):
            st.session_state.single_history = []
            st.session_state.last_single_result = None
            st.rerun()

with tab2:
    st.subheader("Batch Prediction (Unggah File CSV / Excel)")
    st.write(
        "Unggah file `.csv`, `.xlsx`, atau `.xls` berisi kumpulan ulasan untuk diprediksi sekaligus "
        "beserta dashboard visualisasi otomatis."
    )

    if SAMPLE_CSV_PATH.exists():
        st.download_button(
            label="Unduh CSV Sampel Demo (50 Ulasan)",
            data=SAMPLE_CSV_PATH.read_bytes(),
            file_name="sampel_demo_bca_mobile.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    uploaded = st.file_uploader(
        "Pilih file ulasan (CSV atau Excel):",
        type=["csv", "xlsx", "xls"],
        help=f"Maksimal {MAX_BATCH_ROWS:,} baris per sekali unggah.",
    )

    if uploaded is not None:
        ext = Path(uploaded.name).suffix.lower()
        if ext not in {".csv", ".xlsx", ".xls"}:
            st.error(f"Format file '{ext}' tidak didukung. Harap unggah .csv, .xlsx, atau .xls.")
        else:
            try:
                raw_bytes = uploaded.getvalue()
                if not raw_bytes:
                    st.error("File yang diunggah kosong (0 byte).")
                    df_up = None
                elif ext == ".csv":
                    try:
                        df_up = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
                    except UnicodeDecodeError:
                        df_up = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
                else:
                    df_up = pd.read_excel(io.BytesIO(raw_bytes))
            except Exception as exc:
                st.error(f"Gagal membaca file '{uploaded.name}': {exc}")
                df_up = None

            if df_up is not None:
                if df_up.empty:
                    st.error("File tidak memiliki baris data (0 baris).")
                elif len(df_up) > MAX_BATCH_ROWS:
                    st.error(f"Jumlah baris ({len(df_up):,}) melebihi batas maksimal {MAX_BATCH_ROWS:,} baris.")
                else:
                    auto_col = detect_text_column(df_up)
                    cols_list = list(df_up.columns)
                    default_idx = cols_list.index(auto_col) if auto_col in cols_list else 0

                    sel_col = st.selectbox("Pilih kolom yang berisi teks ulasan:", cols_list, index=default_idx)

                    if st.button("Proses Batch & Buat Dashboard", type="primary", icon=":material/upload_file:"):
                        cleaned_list, valid_indices = [], []
                        for idx, val in enumerate(df_up[sel_col].tolist()):
                            c = clean_text(val)
                            if len(c) >= 2 and any(ch.isalpha() for ch in c):
                                valid_indices.append(idx)
                                cleaned_list.append(c)

                        if not valid_indices:
                            st.error(f"Seluruh isi pada kolom '{sel_col}' kosong atau tidak mengandung teks valid.")
                        else:
                            with st.spinner(f"Menganalisis {len(valid_indices):,} ulasan dengan IndoBERT..."):
                                t0 = time.perf_counter()
                                preds = predict_batch_onnx(sess, tokenizer, cleaned_list, batch_size=32)
                                elapsed_s = time.perf_counter() - t0

                            sent_col = ["Kosong / Tidak Valid"] * len(df_up)
                            conf_col = [None] * len(df_up)
                            pos_col = [None] * len(df_up)
                            neg_col = [None] * len(df_up)
                            pos_texts, neg_texts, confs = [], [], []

                            for r_idx, c_txt, p in zip(valid_indices, cleaned_list, preds):
                                sent_col[r_idx] = p["sentiment"]
                                conf_col[r_idx] = p["confidence"]
                                pos_col[r_idx] = p["prob_positive"]
                                neg_col[r_idx] = p["prob_negative"]
                                confs.append(p["confidence"])
                                if p["label_raw"] == "positive":
                                    pos_texts.append(c_txt)
                                else:
                                    neg_texts.append(c_txt)

                            df_res = df_up.copy()
                            df_res["sentimen_prediksi"] = sent_col
                            df_res["confidence_score (%)"] = conf_col
                            df_res["prob_positif (%)"] = pos_col
                            df_res["prob_negatif (%)"] = neg_col

                            st.session_state.batch_result = {
                                "df": df_res,
                                "text_col": sel_col,
                                "filename": f"hasil_sentimen_{Path(uploaded.name).stem}.csv",
                                "pos_texts": pos_texts,
                                "neg_texts": neg_texts,
                                "processed": len(valid_indices),
                                "total": len(df_up),
                                "avg_conf": round(sum(confs) / len(confs), 2) if confs else 0.0,
                                "elapsed_s": round(elapsed_s, 2),
                            }

    if "batch_result" in st.session_state:
        br = st.session_state.batch_result
        df_res = br["df"]
        pos_cnt = len(br["pos_texts"])
        neg_cnt = len(br["neg_texts"])
        proc = br["processed"]
        pos_pct = round(pos_cnt / proc * 100, 1) if proc else 0.0
        neg_pct = round(neg_cnt / proc * 100, 1) if proc else 0.0

        st.divider()
        st.html(
            f"""
            <div class="batch-done-banner">
              <span class="hist-dot pos"></span>
              <span>Selesai memproses {proc:,} dari {br['total']:,} ulasan dalam {br['elapsed_s']} detik.</span>
            </div>
            """
        )

        st.html(
            f"""
            <div class="kpi-grid">
              <div class="kpi-card">
                <div class="kpi-label">Total Diproses</div>
                <div class="kpi-val">{proc:,} / {br['total']:,}</div>
              </div>
              <div class="kpi-card pos">
                <div class="kpi-label">Sentimen Positif</div>
                <div class="kpi-val">{pos_cnt:,} ({pos_pct}%)</div>
              </div>
              <div class="kpi-card neg">
                <div class="kpi-label">Sentimen Negatif</div>
                <div class="kpi-val">{neg_cnt:,} ({neg_pct}%)</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Rata-Rata Keyakinan</div>
                <div class="kpi-val">{br['avg_conf']:.2f}%</div>
              </div>
            </div>
            """
        )

        csv_out = df_res.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="Download Hasil Prediksi (CSV)",
            data=csv_out,
            file_name=br["filename"],
            mime="text/csv",
            type="primary",
            icon=":material/download:",
        )

        st.subheader("Dashboard Visualisasi Otomatis")
        fig_chart = make_sentiment_chart(pos_cnt, neg_cnt, pal)
        st.pyplot(fig_chart)
        plt.close(fig_chart)

        wc_col1, wc_col2 = st.columns(2)
        with wc_col1:
            st.markdown("#### WordCloud — Ulasan Positif")
            fig_wpos = make_wordcloud_fig(br["pos_texts"], "Greens" if not is_dark else "YlGn", pal["chart_bg"])
            if fig_wpos:
                st.pyplot(fig_wpos)
                plt.close(fig_wpos)
            else:
                st.info("Tidak ada ulasan positif untuk dibuat WordCloud.")
        with wc_col2:
            st.markdown("#### WordCloud — Ulasan Negatif")
            fig_wneg = make_wordcloud_fig(br["neg_texts"], "Reds" if not is_dark else "OrRd", pal["chart_bg"])
            if fig_wneg:
                st.pyplot(fig_wneg)
                plt.close(fig_wneg)
            else:
                st.info("Tidak ada ulasan negatif untuk dibuat WordCloud.")

        flt = st.radio("Filter Sentimen:", ["Semua", "Positif", "Negatif"], horizontal=True)
        df_show = df_res if flt == "Semua" else df_res[df_res["sentimen_prediksi"] == flt]
        text_col = br.get("text_col") or detect_text_column(df_res) or df_res.columns[0]
        render_batch_preview(df_show, text_col, len(df_res))
