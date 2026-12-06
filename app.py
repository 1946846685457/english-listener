import streamlit as st
import re
import io
import html
import base64
import requests
import time
import json
import uuid
from gtts import gTTS
from openai import OpenAI
import streamlit.components.v1 as components
import extra_streamlit_components as stx
 
# ================= 🌟 模型配置区 =================
MODEL_NAME = "Qwen/Qwen3.8-27B"
MODEL_FALLBACKS = [
    "Qwen/Qwen3.5-397B-A17B",
    "Qwen/Qwen3.8-Flash-Next",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "ZhipuAI/GLM-4.7-Flash",
]
BASE_URL = "https://api-inference.modelscope.cn/v1"
# ==================================================================
 
st.set_page_config(page_title="智能外语阅读与精听", layout="centered")
st.markdown("""
<style>
.sent-box { font-size: 1.3rem; line-height: 1.9; padding: 4px 0 8px 0; word-break: break-word; }
.sent-box .hl { background-color: #2563eb; color: #ffffff; border-radius: 4px; padding: 0 3px; }
div.stButton > button[kind="primary"] {
    background-color: #2563eb !important;
    border-color: #2563eb !important;
    color: white !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}
div[data-testid="stVerticalBlock"] > div.stButton > button:has(div:contains("⬜")) {
    background-color: #f0f2f6 !important;
    color: transparent !important;
    border: 1px solid #e0e2e6 !important;
}
</style>
""", unsafe_allow_html=True)
st.title("🎧 智能外语精听")
 
@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url=BASE_URL, timeout=90, max_retries=1)
    except Exception:
        return None
 
client = get_client()
cookie_manager = stx.CookieManager()

LANG_DICT = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}
 
default_states = {
    "view": "start", # start -> input -> reading -> detail -> lookup
    "sentences": [], "idx": 0,
    "audio_bytes": b"", "audio_ts": 0, "autoplay": False,
    "us_audio": b"", "uk_audio": b"",
    "word_info": "", "current_word": "", "selected_word": "",
    "us_phonetic": "", "uk_phonetic": "",
    "word_audio": b"", "word_index": -1, "is_locked": False,
    "raw_text": "", "current_lang": "英语 (English)",
    "model_chain": [], "model_pos": 0, "model_note": "", "degraded_note": "",
    "_cookie_read": False, "_restored": False,
    "unlocked_words": set(), "search_word": "", 
    "parse_trans": "", "parse_phon": "",
    "slow_mode": False, "blind_mode": True,
    "last_view": "input"
}
for k, v in default_states.items():
    if k not in st.session_state:
        st.session_state[k] = v
 
# ================= 模型可用性 =================
@st.cache_data(ttl=1800, show_spinner=False)
def list_free_models():
    try:
        r = requests.get(f"{BASE_URL}/models", timeout=10)
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]
    except Exception:
        return []
 
def build_chain():
    models = list_free_models()
    pref, seen = [], set()
    for m in [MODEL_NAME] + MODEL_FALLBACKS:
        if m and m not in seen:
            seen.add(m); pref.append(m)
    if not models: return [MODEL_NAME], "⚠️ 无法获取免费模型清单"
    alive = [m for m in pref if m in models]
    if not alive: return [MODEL_NAME], "⚠️ 配置模型不可用"
    if MODEL_NAME not in models: return alive, f"⚠️ 自动改用 `{alive[0]}`"
    return alive, ""
 
def current_model():
    chain = st.session_state.get("model_chain") or [MODEL_NAME]
    pos = min(st.session_state.get("model_pos", 0), len(chain) - 1)
    return chain[pos]
 
def is_model_missing(low_msg):
    return any(k in low_msg for k in ("404", "model not found", "does not exist", "no such model"))
 
def explain_error(msg):
    low = msg.lower()
    if "401" in msg or "authentication" in low: return "鉴权失败：检查 API_KEY"
    if is_model_missing(low): return "模型不存在"
    if "429" in msg or "rate limit" in low: return "触发限额"
    if "timeout" in low or "connection" in low: return "请求超时"
    return msg
 
def ask_model(prompt, max_tokens=3000, temperature=0.1):
    if not client: return None, "未配置 API_KEY。"
    chain = st.session_state.get("model_chain") or [MODEL_NAME]
    start = min(st.session_state.get("model_pos", 0), len(chain) - 1)
    last_err = ""
    for pos in range(start, len(chain)):
        model = chain[pos]
        try:
            resp = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=max_tokens)
        except Exception as e:
            msg = str(e)
            last_err = explain_error(msg)
            if is_model_missing(msg.lower()):
                st.session_state["model_pos"] = pos + 1
                if pos + 1 < len(chain):
                    st.session_state["degraded_note"] = f"`{model}` 已不可用，自动切到 `{chain[pos + 1]}`。"
                continue
            return None, last_err
        st.session_state["model_pos"] = pos
        try:
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            if text: return text, None
            return None, f"空内容。"
        except Exception as e:
            return None, f"解析返回失败：{e}"
    return None, f"全部备选不可用，最后错误：{last_err}"
 
# ================= 基础工具 =================
def make_audio(text, lang_code="en", slow=False):
    try:
        clean_text = re.sub(r"[^\w\s'-]", "", text).strip()
        if not clean_text: clean_text = text
        tts = gTTS(text=clean_text, lang=lang_code, slow=slow)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except: return b""
 
def download_audio(url):
    if not url: return b""
    try:
        r = requests.get(url, timeout=6)
        if r.status_code == 200 and len(r.content) > 1000: return r.content
    except: pass
    return b""
 
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s*|\n+', (text or "").strip())
    return [p.strip() for p in parts if p.strip()]
 
def get_clean_phonetics(word, lang_code="en"):
    if lang_code != "en": return {"us_text": "", "uk_text": "", "us_audio": "", "uk_audio": ""}
    res = {"us_text": "", "uk_text": "", "us_audio": "", "uk_audio": ""}
    try:
        r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=4)
        if r.status_code != 200: return res
        data = r.json()
        if not isinstance(data, list) or not data: return res
        for p in data[0].get("phonetics", []):
            a = (p.get("audio") or "").lower()
            t = (p.get("text") or "").strip("/")
            if "-us.mp3" in a and not res["us_audio"]: res["us_text"], res["us_audio"] = t, p.get("audio", "")
            elif "-uk.mp3" in a and not res["uk_audio"]: res["uk_text"], res["uk_audio"] = t, p.get("audio", "")
        if not res["us_audio"] and data[0].get("phonetics"):
            res["us_audio"] = data[0]["phonetics"][0].get("audio", "")
            res["us_text"] = (data[0]["phonetics"][0].get("text") or "").strip("/")
    except: pass
    return res
 
def set_audio(audio):
    st.session_state.audio_bytes = audio
    st.session_state.audio_ts = int(time.time() * 1000)
    st.session_state.autoplay = True
 
def render_audio(autoplay=False):
    if not st.session_state.audio_bytes: return
    b64 = base64.b64encode(st.session_state.audio_bytes).decode("utf-8")
    auto = "autoplay" if autoplay else ""
    ts = st.session_state.get("audio_ts", 0)
    components.html(f'<audio {auto} controls style="width:100%;"><source src="data:audio/mp3;base64,{b64}#t={ts}"></audio>', height=60)
    st.session_state.autoplay = False

def sentence_html(sent, selected):
    if not selected: return f"<div class='sent-box'>{html.escape(sent)}</div>"
    out = []
    tokens = re.split(r"(\s+)", sent)
    for tok in tokens:
        if not tok: continue
        if tok.isspace(): out.append(tok); continue
        clean = re.sub(r"[^\w'-]", "", tok).lower()
        out.append(f"<span class='hl'>{html.escape(tok)}</span>" if clean and clean == selected else html.escape(tok))
    return f"<div class='sent-box'>{''.join(out)}</div>"

# ================= 进度保存机制 =================
def force_save_now():
    try:
        payload = json.dumps({
            "raw": st.session_state.raw_text[:1800],
            "idx": st.session_state.idx,
            "lang": st.session_state.current_lang,
            "view": st.session_state.view if st.session_state.view not in ["start", "lookup"] else "input"
        }, ensure_ascii=False)
        if len(payload) < 3800:
            cookie_manager.set("app_state", payload, expires_at=None)
    except Exception: pass

if not st.session_state["_cookie_read"]:
    st.session_state["_cookie_read"] = True
    try:
        _saved = cookie_manager.get(cookie="app_state")
    except Exception:
        _saved = None
    if _saved and not st.session_state["_restored"]:
        try:
            d = json.loads(_saved)
            st.session_state.raw_text = d.get("raw", "")
            st.session_state.current_lang = d.get("lang", "英语 (English)")
            st.session_state.idx = int(d.get("idx", 0) or 0)
            st.session_state.sentences = split_sentences(st.session_state.raw_text)
            if st.session_state.sentences:
                st.session_state.idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
            v = d.get("view", "input")
            if v in ["input", "reading", "detail"]: st.session_state.view = v
            st.session_state["_restored"] = True
        except Exception: pass

st.session_state["model_chain"], st.session_state["model_note"] = build_chain()
lang_name = st.session_state.current_lang.split(" ")[0]
lang_code = LANG_DICT.get(st.session_state.current_lang, "en")

# ================= 侧边栏 =================
if st.session_state.view != "start":
    with st.sidebar:
        st.header("🔍 单词搜索")
        with st.form("search_form"):
            search_in = st.text_input(f"搜索{lang_name}单词", key="sb_search_input")
            if st.form_submit_button("🔍 搜索", use_container_width=True) and search_in.strip():
                clean_search = search_in.strip().lower()
                st.session_state.selected_word, st.session_state.current_word = clean_search, clean_search
                st.session_state.word_index, st.session_state.word_info = -1, ""
                ph = get_clean_phonetics(clean_search, lang_code)
                st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                st.session_state.us_audio, st.session_state.uk_audio = download_audio(ph["us_audio"]), download_audio(ph["uk_audio"])
                st.session_state["word_audio"] = st.session_state.us_audio if st.session_state.us_audio else make_audio(clean_search, lang_code)
                st.session_state.last_view = st.session_state.view
                st.session_state.view = "detail"
                st.rerun()

        st.divider()
        st.info("去掉了生词本，专注于精听。")

# ================= 视图 0：初始语言选择页 =================
if st.session_state.view == "start":
    st.info("欢迎使用，请先选择你要学习的外语。选定后进入专属页面。")
    lang_option = st.radio("选择语言", list(LANG_DICT.keys()))
    if st.button("🔒 锁定并进入", use_container_width=True, type="primary"):
        st.session_state.current_lang = lang_option
        st.session_state.view = "input"
        force_save_now()
        st.rerun()

# ================= 视图 1：输入页 =================
elif st.session_state.view == "input":
    st.success(f"当前语言：{st.session_state.current_lang}")
    c1, c2 = st.columns([1, 1])
    if c1.button("🔄 切换语言", use_container_width=True):
        st.session_state.view = "start"
        st.rerun()
    if c2.button("🔍 独立查词", use_container_width=True):
        st.session_state.view = "lookup"
        st.rerun()

    raw_text = st.text_area("粘贴外语文本", height=200, value=st.session_state.raw_text)
    st.session_state.raw_text = raw_text
 
    if st.button("开始逐句精听", use_container_width=True, type="primary", key="in_start"):
        sents = split_sentences(raw_text)
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.view = "reading"
            st.session_state.selected_word = ""
            st.session_state.word_index = -1
            st.session_state.unlocked_words = set() 
            st.session_state.audio_bytes = make_audio(sents[0], lang_code, slow=st.session_state.slow_mode)
            st.session_state.autoplay = False 
            force_save_now()
            st.rerun()

# ================= 视图 2：阅读页（精听页） =================
elif st.session_state.view == "reading":
    # 顶部控制栏
    col_back, col_lookup = st.columns([1, 1])
    if col_back.button("⬅️ 导入", use_container_width=True, key="rd_back"):
        st.session_state.view = "input"
        st.session_state.selected_word = ""
        st.rerun()
    if col_lookup.button("🔍 查词", use_container_width=True):
        st.session_state.view = "lookup"
        st.rerun()
    
    c_slow, c_blind = st.columns(2)
    st.session_state.slow_mode = c_slow.toggle("🐢 慢速朗读", value=st.session_state.slow_mode, key="rd_slow")
    st.session_state.blind_mode = c_blind.toggle("🧩 遮挡单词(盲听)", value=st.session_state.blind_mode, key="rd_blind")
 
    # 进度与跳转
    total_sents = len(st.session_state.sentences)
    col_prog, col_jump = st.columns([2, 1])
    with col_prog:
        st.progress((st.session_state.idx + 1) / total_sents)
        st.caption(f"第 {st.session_state.idx + 1} / {total_sents} 句")
    with col_jump:
        jump_idx = st.number_input("跳转到", min_value=1, max_value=total_sents, value=st.session_state.idx + 1, step=1, label_visibility="collapsed")
        if jump_idx != st.session_state.idx + 1:
            st.session_state.idx = jump_idx - 1
            st.session_state.selected_word = ""
            st.session_state.unlocked_words = set()
            force_save_now()
            st.rerun()

    sent = st.session_state.sentences[st.session_state.idx]
 
    # 盲听逻辑：关闭盲听显示原文，开启盲听隐藏原文
    if st.session_state.blind_mode:
        st.markdown("<div style='color:#999; font-style:italic; padding: 10px 0;'>🙈 已开启盲听，请点击下方白块</div>", unsafe_allow_html=True)
    else:
        st.markdown(sentence_html(sent, st.session_state.get("selected_word", "")), unsafe_allow_html=True)
 
    # 单词方块区（强制3列）
    words = re.findall(r"[\w'-]+[.,!?;:]*", sent)
    cols = st.columns(3) 
    for i, w in enumerate(words):
        clean = re.sub(r"[^\w'-]", "", w).lower()
        is_selected = (clean == st.session_state.get("selected_word", ""))
        is_unlocked = (i in st.session_state.unlocked_words)
        
        show_word = (not st.session_state.blind_mode) or is_unlocked
        btn_label = w if show_word else "⬜"
        btn_type = "primary" if is_selected else "secondary"
        
        with cols[i % 3]:
            if st.button(btn_label, key=f"wd_{st.session_state.idx}_{i}", use_container_width=True, type=btn_type):
                if not show_word:
                    st.session_state.unlocked_words.add(i)
                    st.rerun()
                else:
                    st.session_state.selected_word, st.session_state.current_word = clean, clean
                    st.session_state.word_index, st.session_state.word_info = i, ""
                    
                    ph = get_clean_phonetics(clean, lang_code)
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                    st.session_state.us_audio, st.session_state.uk_audio = download_audio(ph["us_audio"]), download_audio(ph["uk_audio"])
                    st.session_state["word_audio"] = st.session_state.us_audio if st.session_state.us_audio else make_audio(clean, lang_code, slow=st.session_state.slow_mode)
                    
                    # 点击立刻发声
                    set_audio(st.session_state["word_audio"])
                    st.rerun()
 
    render_audio(autoplay=st.session_state.autoplay)
 
    # 选中词操作区
    if st.session_state.get("selected_word"):
        sel_word, wi = st.session_state.selected_word, st.session_state.get("word_index", -1)
        us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
        uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
        
        # 只有音标不同才同时显示
        if us_p and uk_p and us_p != uk_p:
            ph_line = f"美 {us_p}  英 {uk_p}"
        elif us_p:
            ph_line = f"美 {us_p}"
        elif uk_p:
            ph_line = f"英 {uk_p}"
        else:
            ph_line = ""
            
        if ph_line: 
            st.markdown(f"**已选：{html.escape(sel_word)}** <span style='color:#666;font-size:0.9rem;'>{ph_line}</span>", unsafe_allow_html=True)
        else: 
            st.markdown(f"**已选：{html.escape(sel_word)}**")
        
        # 只有存在不同的英式音频/音标时，才显示英音按钮
        has_diff_uk = bool((st.session_state.uk_audio and st.session_state.uk_audio != st.session_state.us_audio) or (uk_p and uk_p != us_p))

        if has_diff_uk:
            ob1, ob2, ob3 = st.columns(3)
            if ob1.button("🔊 美音", use_container_width=True, key=f"rd_us_{wi}"): play_audio(st.session_state.get("word_audio"))
            if ob2.button("🇬🇧 英音", use_container_width=True, key=f"rd_uk_{wi}"): play_audio(st.session_state.uk_audio if st.session_state.uk_audio else make_audio(sel_word, "en", slow=st.session_state.slow_mode))
            if ob3.button("🔍 查看详情", use_container_width=True, type="primary", key=f"rd_d_{wi}"):
                st.session_state.last_view = "reading"
                st.session_state.view = "detail"; st.rerun()
        else:
            ob1, ob2 = st.columns(2)
            if ob1.button("🔊 播放发音", use_container_width=True, key=f"rd_play_{wi}"): play_audio(st.session_state.get("word_audio"))
            if ob2.button("🔍 查看详情", use_container_width=True, type="primary", key=f"rd_d_{wi}"):
                st.session_state.last_view = "reading"
                st.session_state.view = "detail"; st.rerun()
 
    st.divider()
 
    # 底部控制区
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 重播整句", use_container_width=True, key="rd_sent_play"):
        play_audio(make_audio(sent, lang_code, slow=st.session_state.slow_mode))
    if c2.button("⬅️ 上一句", disabled=(st.session_state.idx == 0), use_container_width=True, key=f"rd_prev_{st.session_state.idx}"):
        st.session_state.idx -= 1
        st.session_state.selected_word = ""
        st.session_state.word_index = -1
        st.session_state.unlocked_words = set()
        force_save_now()
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code, slow=st.session_state.slow_mode))
    if c3.button("下一句 ▶️", disabled=(st.session_state.idx >= len(st.session_state.sentences) - 1), use_container_width=True, key=f"rd_next_{st.session_state.idx}"):
        st.session_state.idx += 1
        st.session_state.selected_word = ""
        st.session_state.word_index = -1
        st.session_state.unlocked_words = set()
        force_save_now()
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code, slow=st.session_state.slow_mode))
 
    st.write("---")
    st_col1, st_col2 = st.columns(2)
    if st_col1.button("🌐 句子翻译", use_container_width=True):
        if client:
            with st.spinner("翻译中..."):
                prompt = f"将以下{lang_name}句子翻译为中文，只输出翻译结果：'{sent}'"
                text, err = ask_model(prompt, max_tokens=1000)
                st.session_state.parse_trans = text if text else f"错误：{err}"
    if st_col2.button("🗣️ 读法解析", use_container_width=True):
        if client:
            with st.spinner("分析中..."):
                prompt = f"请分析{lang_name}句子：'{sent}'。只输出：1. 发音/语调技巧 2. 意群停顿。极简，不要废话。"
                text, err = ask_model(prompt, max_tokens=1500)
                st.session_state.parse_phon = text if text else f"错误：{err}"

    if st.session_state.parse_trans: st.success(f"**翻译：** {st.session_state.parse_trans}")
    if st.session_state.parse_phon: st.info(f"**解析：**\n{st.session_state.parse_phon}")

# ================= 视图：独立查词页面 =================
elif st.session_state.view == "lookup":
    st.button("⬅️ 返回", key="lk_back", on_click=lambda: st.session_state.update(view=st.session_state.last_view))
    st.subheader(f"🔍 {lang_name}单词查询")
    with st.form("lookup_form"):
        lookup_word = st.text_input("输入你要查询的单词")
        submit = st.form_submit_button("开始查询", use_container_width=True, type="primary")
        if submit and lookup_word.strip():
            clean_search = lookup_word.strip().lower()
            st.session_state.selected_word, st.session_state.current_word = clean_search, clean_search
            st.session_state.word_index, st.session_state.word_info = -1, ""
            ph = get_clean_phonetics(clean_search, lang_code)
            st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
            st.session_state.us_audio, st.session_state.uk_audio = download_audio(ph["us_audio"]), download_audio(ph["uk_audio"])
            st.session_state["word_audio"] = st.session_state.us_audio if st.session_state.us_audio else make_audio(clean_search, lang_code)
            st.session_state.last_view = "lookup"
            st.session_state.view = "detail"
            st.rerun()

# ================= 视图 3：查词详情页 =================
elif st.session_state.view == "detail":
    back_label = "⬅️ 返回阅读" if st.session_state.last_view == "reading" else "⬅️ 返回"
    st.button(back_label, key="dt_back", on_click=lambda: st.session_state.update(view=st.session_state.last_view))
 
    word = st.session_state.current_word
    us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
    uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
    
    # 修复详情页音标显示
    if lang_code == "en":
        if us_p and uk_p and us_p != uk_p: ph_display = f"美 {us_p}  英 {uk_p}"
        elif us_p: ph_display = f"美 {us_p}"
        elif uk_p: ph_display = f"英 {uk_p}"
        else: ph_display = ""
    else:
        ph_display = ""
 
    st.markdown(f"## {word} <span style='font-size:18px; color:gray;'>{ph_display}</span>", unsafe_allow_html=True)
    
    render_audio()
    if lang_code == "en" and st.session_state.uk_audio and st.session_state.uk_audio != st.session_state.us_audio:
        if st.button("切换听英式发音", key="dt_play_uk"):
            play_audio(st.session_state.uk_audio)

    st.divider()
 
    if not st.session_state.word_info:
        if client:
            with st.spinner("AI 正在结合语境分析..."):
                sent = st.session_state.sentences[st.session_state.idx] if st.session_state.sentences else ""
                context_str = f"用户在句子 '{sent}' 中点击了 '{word}'。" if sent else f"用户查询了单词 '{word}'。"
                
                if lang_code == "ja":
                    prompt = f"""你是精通日语的专家。{context_str}
请极简输出（禁止废话）：
1. 假名读音：（如果是汉字词必须标出平假名）
2. 文中释义：
3. 其他释义：
4. 常见变形：（如动词变形等）
5. 常用例句及中文翻译（如果是基础词可省略）"""
                elif lang_code == "fr":
                    prompt = f"""你是精通法语的专家。{context_str}
请极简输出（禁止废话）：
1. 国际音标 (IPA)：
2. 文中释义：（必须标明词性）
3. 其他释义：
4. 常见变形：（动词变位等）
5. 常用例句及中文翻译"""
                else:
                    prompt = f"""你是精通英语的语言专家。{context_str}
请极简输出（禁止输出音标，禁止废话）：
1. 原形：
2. 文中释义：（必须标明词性，如 n., v., adj. 等）
3. 其他释义：（必须标明词性）
4. 常见变形：（只列出原形，用逗号隔开）
5. 常用例句：（如果该词是基础高频词汇，请直接跳过此项，不要写“无”。否则输出例句并附带翻译）
6. 词根拆解：（若是医学词才写，否则跳过此项）"""
                text, err = ask_model(prompt, max_tokens=3000, temperature=0.1)
                st.session_state.word_info = text if text else f"查询失败：{err}"
        else:
            st.session_state.word_info = "未配置 API_KEY。"
 
    info = st.session_state.word_info
    example_match = re.search(r"5\. 常用例句：(.*?)(?=\n6\.|$)", info, re.DOTALL)
    example_text = example_match.group(1).strip() if example_match else ""
    
    def_matches = re.search(r"4\. 常见变形：(.*?)(?=\n5\.|$)", info, re.DOTALL)
    if def_matches:
        def_text = def_matches.group(1).strip()
        info = info.replace(f"4. 常见变形：{def_text}", "")
        st.markdown("### 4. 常见变形")
        def_words = re.findall(r"[\w'-]+", def_text)
        if def_words and def_text.lower() not in ["无", "none"]:
            d_cols = st.columns(4)
            for idx_def, dw in enumerate(def_words):
                if d_cols[idx_def % 4].button(dw, key=f"def_{idx_def}"):
                    st.session_state.current_word = dw.lower()
                    st.session_state.word_info = ""
                    ph = get_clean_phonetics(dw.lower(), lang_code)
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                    st.session_state.us_audio, st.session_state.uk_audio = download_audio(ph["us_audio"]), download_audio(ph["uk_audio"])
                    st.session_state["word_audio"] = st.session_state.us_audio if st.session_state.us_audio else make_audio(dw.lower(), lang_code, slow=st.session_state.slow_mode)
                    st.rerun()
        else:
            st.caption("无常用变形")

    if "4. 常见变形" not in info or def_matches:
        st.info(info.strip())

    if example_text:
        st.markdown("### 5. 常用例句")
        st.write(example_text)
        # 提取例句并赋予发音
        eng_sent_match = re.search(r"([A-Z][^.!?]*[.!?])", example_text)
        if eng_sent_match:
            eng_sent = eng_sent_match.group(1).strip()
            if st.button("🔊 朗读此例句", key="play_example"):
                # 这里直接生成并覆盖当前播放器
                set_audio(make_audio(eng_sent, lang_code, slow=st.session_state.slow_mode))
                st.rerun()
            with st.expander("查看例句翻译"):
                chn_text = re.sub(r"([A-Z][^.!?]*[.!?])", "", example_text).strip()
                st.write(chn_text)
