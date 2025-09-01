import io
import re
from collections import Counter
from typing import Set, List

import numpy as np
from PIL import Image
import streamlit as st
from wordcloud import WordCloud

# -------------------------
# Helper: basic English stopwords (no external downloads)
# -------------------------
BASIC_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing",
    "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
}

# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="Word Cloud Builder", page_icon="☁️")
st.title("☁️ Word Cloud Builder")
st.caption("Beginner‑friendly Streamlit app. Paste text, tweak options, and download your cloud.")

with st.sidebar:
    st.header("Input")
    input_mode = st.radio("Choose input method", ["Paste text", "Upload .txt file"], index=0)

    raw_text = ""
    if input_mode == "Paste text":
        raw_text = st.text_area(
            "Paste or type your text here",
            height=200,
            placeholder="Paste any text…",
        )
    else:
        up = st.file_uploader("Upload a plain text file (.txt)", type=["txt"]) 
        if up is not None:
            raw_text = up.read().decode("utf-8", errors="ignore")

    st.divider()
    st.header("Options")
    width = st.slider("Image width (px)", min_value=400, max_value=2000, value=1280, step=20)
    height = st.slider("Image height (px)", min_value=300, max_value=1500, value=720, step=10)
    max_words = st.slider("Max words", 50, 1000, 300, step=25)
    background_color = st.color_picker("Background", value="#ffffff")
    colormap = st.selectbox(
        "Color map",
        [
            "viridis", "plasma", "inferno", "magma", "cividis", "Blues", "Greens", "Reds", "Purples",
            "coolwarm", "Spectral", "rainbow", "tab10", "Set2",
        ],
        index=0,
    )
    random_state = st.number_input("Random seed (for reproducibility)", min_value=0, value=42)

    st.subheader("Stopwords")
    use_basic_sw = st.checkbox("Remove common English stopwords", value=True)
    custom_stopwords_text = st.text_area(
        "Extra stopwords (comma‑separated)",
        placeholder="e.g. company, project, placeholder",
        height=80,
    )

    st.subheader("Mask (optional)")
    mask_file = st.file_uploader("Upload a mask image (.png/.jpg)", type=["png", "jpg", "jpeg"], key="mask")

# -------------------------
# Preprocess text
# -------------------------
def normalize_text(s: str) -> List[str]:
    # Lowercase, keep letters/numbers/space, split on whitespace
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t]
    return tokens

# Build stopword set
stopwords: Set[str] = set()
if use_basic_sw:
    stopwords |= {w.lower() for w in BASIC_STOPWORDS}
if custom_stopwords_text.strip():
    extra = {w.strip().lower() for w in custom_stopwords_text.split(",") if w.strip()}
    stopwords |= extra

# Prepare mask
mask_array = None
if mask_file is not None:
    try:
        mask_img = Image.open(mask_file).convert("L")  # grayscale mask
        # Invert light/dark if needed: WordCloud treats white as 'masked out'
        # We'll threshold so non-white areas become the mask shape
        arr = np.array(mask_img)
        # Normalize to 0..255
        if arr.max() <= 1.0:
            arr = (arr * 255).astype("uint8")
        mask_array = np.where(arr > 250, 255, arr)  # keep white as background
    except Exception as e:
        st.warning(f"Couldn't read mask image: {e}")
        mask_array = None

# -------------------------
# Generate
# -------------------------
generate = st.button("Generate Word Cloud", type="primary")

if generate:
    if not raw_text.strip():
        st.error("Please provide some text (paste or upload a file).")
        st.stop()

    tokens = normalize_text(raw_text)
    if stopwords:
        tokens = [t for t in tokens if t not in stopwords]

    if not tokens:
        st.error("After removing stopwords, no words remain. Try disabling stopwords or adding more text.")
        st.stop()

    # Build frequencies for optional display
    freq = Counter(tokens)

    wc = WordCloud(
        width=width,
        height=height,
        background_color=background_color,
        max_words=max_words,
        colormap=colormap,
        stopwords=stopwords,
        mask=mask_array,
        random_state=int(random_state),
    )
    wc.generate_from_frequencies(freq)

    img = wc.to_image()

    st.subheader("Preview")
    st.image(img, caption="Generated word cloud", use_container_width=True)

    # Downloads: PNG and JPG (96 DPI)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    st.download_button(
        "Download PNG",
        data=png_buf.getvalue(),
        file_name="wordcloud.png",
        mime="image/png",
    )

    jpg_buf = io.BytesIO()
    # Ensure RGB and set 96 DPI metadata
    img_rgb = img.convert("RGB")
    img_rgb.save(jpg_buf, format="JPEG", quality=95, dpi=(96, 96))
    st.download_button(
        "Download JPG (96 DPI)",
        data=jpg_buf.getvalue(),
        file_name="wordcloud_96dpi.jpg",
        mime="image/jpeg",
    )

    st.divider()
    st.subheader("Top words")
    # Show top 30 words
    top_items = freq.most_common(30)
    st.dataframe({"word": [w for w, _ in top_items], "count": [c for _, c in top_items]})

else:
    st.info("Paste text or upload a .txt file, adjust options, then click **Generate Word Cloud**.")
