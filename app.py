import streamlit as st
import re
import io
from gtts import gTTS

st.set_page_config(page_title="逐句英语精听", layout="centered")
st.title("🎧 逐句英语精听")

def split_sentences(text):
    text = text.strip()
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    return [p.strip() for p in parts if p.strip()]

def make_audio(text):
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    return buf.getvalue()

if "sentences" not in st.session_state:
    st.session_state.sentences = []
if "idx" not in st.session_state:
    st.session_state.idx = 0
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "autoplay" not in st.session_state:
    st.session_state.autoplay = False

raw_text = st.text_area(
    "粘贴英语文本",
    height=160,
    key="raw_text",
    placeholder="Paste your English text here..."
)

if st.button("导入并开始逐句听", use_container_width=True):
    sents = split_sentences(st.session_state.raw_text)
    if sents:
        st.session_state.sentences = sents
        st.session_state.idx = 0
        st.session_state.audio_bytes = make_audio(sents[0])
        st.session_state.autoplay = True
        st.rerun()
    else:
        st.warning("没有识别到句子，请检查文本。")

sents = st.session_state.sentences

if sents:
    idx = min(st.session_state.idx, len(sents) - 1)
    st.session_state.idx = idx
    sent = sents[idx]

    st.progress((idx + 1) / len(sents))
    st.caption(f"第 {idx + 1} / {len(sents)} 句")
    st.markdown(f"### {sent}")

    if st.session_state.audio_bytes:
        st.audio(
            st.session_state.audio_bytes,
            format="audio/mp3",
            autoplay=st.session_state.autoplay
        )
        st.session_state.autoplay = False

    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("🔊 重播", use_container_width=True):
            st.session_state.audio_bytes = make_audio(sent)
            st.session_state.autoplay = True
            st.rerun()

    with c2:
        if st.button("⬅️ 上一句", disabled=(idx == 0), use_container_width=True):
            st.session_state.idx = idx - 1
            st.session_state.audio_bytes = make_audio(sents[st.session_state.idx])
            st.session_state.autoplay = True
            st.rerun()

    with c3:
        if st.button("下一句 ▶️", disabled=(idx >= len(sents) - 1), use_container_width=True):
            st.session_state.idx = idx + 1
            st.session_state.audio_bytes = make_audio(sents[st.session_state.idx])
            st.session_state.autoplay = True
            st.rerun()

else:
    st.info("粘贴文本后，点“导入并开始逐句听”。")
