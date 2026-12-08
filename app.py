import streamlit as st
import re
import io
import html
import base64
import requests
import time
import json
import uuid
import zlib
from gtts import gTTS
from openai import OpenAI
import streamlit.components.v1 as components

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
div.stButton > button[kind="primary"] { background-color: #2563eb !important; border-color: #2563eb !important; color: white !important; }
div.stButton > button[kind="primary"]:hover { background-color: #1d4ed8 !important; border-color: #1d4ed8 !important; }

/* 🎧 倾听模式：强制 3 列白块 */
.st-key-word_grid [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.25rem !important; }
.st-key-word_grid [data-testid="stHorizontalBlock"] > div { flex: 1 1 0% !important; min-width: 0 !important; width: 0 !important; padding: 0 2px !important; }
.st-key-word_grid div.stButton, .st-key-word_grid div.stButton > button { width: 100% !important; min-width: 0 !important; }
.st-key-word_grid div.stButton > button { white-space: normal; overflow-wrap: anywhere; min-height: 2.6rem; padding-left: 0.25rem; padding-right: 0.25rem; }

/* 📖 精读模式：绝杀！打穿手机端的 100% 限制 */
.st-key-word_grid_intensive [data-testid="stVerticalBlock"] {
    display: flex !important; 
    flex-direction: row !important; 
    flex-wrap: wrap !important;
    gap: 0px 4px !important; /* 控制单词之间的间距 */
    align-items: baseline !important;
    line-height: 2.0 !important;
}
/* 强行让外层包裹盒子变成内联元素，打破宽度的限制 */
.st-key-word_grid_intensive [data-testid="stElementContainer"] {
    display: inline-flex !important; 
    width: auto !important; 
    margin: 0 !important;
    padding: 0 !important;
}
.st-key-word_grid_intensive div.stButton {
    display: inline-flex !important; 
    width: auto !important;
    margin: 0 !important;
}
/* 彻底剥掉按钮的一切伪装 */
.st-key-word_grid_intensive div.stButton > button {
    background-color: transparent !important; 
    border: none !important; 
    box-shadow: none !important;
    padding: 0 2px !important; 
    margin: 0 !important; 
    min-height: auto !important; 
    font-size: 1.3rem !important; 
    color: inherit !important; 
    line-height: 1.9 !important; 
    text-align: left !important; 
    border-radius: 4px !important;
    white-space: normal !important; 
}
.st-key-word_grid_intensive div.stButton > button:hover { 
    color: #2563eb !important; 
    background-color: #e6f0ff !important; 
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
LANG_DICT = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}

default_states = {
    "view": "start", "sentences": [], "idx": 0, "read_mode": "listening",
    "audio_players": {k: {"bytes": b"", "ts": 0, "autoplay": False} for k in ["sentence", "word", "detail", "example"]},
    "us_audio": b"", "uk_audio": b"", "word_info": "", "word_data": None,
    "current_word": "", "selected_word": "", "us_phonetic": "", "uk_phonetic": "",
    "word_audio": b"", "word_index": -1, "is_locked": False, "raw_text": "",
    "current_lang": "英语 (English)", "model_chain": [], "model_pos": 0,
    "model_note": "", "degraded_note": "",
    "unlocked_words": set(), "search_word": "", "parse_trans": "", "parse_phon": "",
    "slow_mode": False, "blind_mode": True, "last_view": "input",
    "_url_loaded": False 
}
for k, v in default_states.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ================= 🌟 URL 本地记忆 =================
def save_state_to_url():
    try:
        state = {
            "r": st.session_state.raw_text,
            "i": st.session_state.idx,
            "l": LANG_DICT.get(st.session_state.current_lang, "en"),
            "m": st.session_state.read_mode
        }
        compressed = zlib.compress(json.dumps(state).encode("utf-8"))
        b64 = base64.urlsafe_b64encode(compressed).decode("utf-8").rstrip("=")
        if len(b64) > 3000:
            state["r"] = st.session_state.raw_text[:1000]
            compressed = zlib.compress(json.dumps(state).encode("utf-8"))
            b64 = base64.urlsafe_b64encode(compressed).decode("utf-8").rstrip("=")
        st.query_params["state"] = b64
    except Exception: pass

def load_state_from_url():
    if not st.session_state["_url_loaded"]:
        st.session_state["_url_loaded"] = True
        if "state" in st.query_params:
            try:
                b64 = st.query_params["state"]
                b64 += "=" * ((4 - len(b64) % 4) % 4)
                compressed = base64.urlsafe_b64decode(b64)
                state = json.loads(zlib.decompress(compressed).decode("utf-8"))
                
                st.session_state.raw_text = state.get("r", "")
                st.session_state.idx = state.get("i", 0)
                st.session_state.read_mode = state.get("m", "listening")
                
                lang_code_saved = state.get("l", "en")
                for k, v in LANG_DICT.items():
                    if v == lang_code_saved:
                        st.session_state.current_lang = k
                        break
                
                if st.session_state.raw_text:
                    parts = re.split(r"(?<=[.!?])\s*|\n+", st.session_state.raw_text.strip())
                    st.session_state.sentences = [p.strip() for p in parts if p.strip()]
                    if st.session_state.sentences:
                        st.session_state.idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
                        st.session_state.view = "reading"
            except Exception: pass

load_state_from_url()

# ================= 模型可用性 =================
@st.cache_data(ttl=1800, show_spinner=False)
def list_free_models():
    try:
        r = requests.get(f"{BASE_URL}/models", timeout=10)
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]
    except Exception: return []

def build_chain():
    models = list_free_models()
    pref, seen = [], set()
    for m in [MODEL_NAME] + MODEL_FALLBACKS:
        if m and m not in seen: seen.add(m); pref.append(m)
    if not models: return [MODEL_NAME], "⚠️ 无法获取免费模型清单"
    alive = [m for m in pref if m in models]
    if not alive: return [MODEL_NAME], "⚠️ 配置模型不可用"
    if MODEL_NAME not in models: return alive, f"⚠️ 自动改用 `{alive[0]}`"
    return alive, ""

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
            return (text, None) if text else (None, "空内容。")
        except Exception as e: return None, f"解析返回失败：{e}"
    return None, f"全部备选不可用，最后错误：{last_err}"

# ================= 基础工具 =================
def get_tts_text(text, lang_code):
    if lang_code == "ja" and text in ["は", "へ", "を"]:
        if text == "は": return "わ"
        if text == "へ": return "え"
        if text == "を": return "お"
    return text

def make_audio(text, lang_code="en", slow=False):
    try:
        clean_text = re.sub(r"[^\w\s'-]", "", get_tts_text(text, lang_code), flags=re.UNICODE).strip()
        if not clean_text: clean_text = text
        tts = gTTS(text=clean_text, lang=lang_code, slow=slow)
        buf = io.BytesIO(); tts.write_to_fp(buf); return buf.getvalue()
    except Exception: return b""

def download_audio(url):
    if not url: return b""
    try:
        r = requests.get(url, timeout=6)
        if r.status_code == 200 and len(r.content) > 1000: return r.content
    except Exception: pass
    return b""

def get_words(sent, lang_code):
    if lang_code in ["en", "fr"]:
        return re.findall(r"[\w'-]+[.,!?;:]*", sent, flags=re.UNICODE)
    elif lang_code == "ja":
        pattern = r'([\u3040-\u309F]+|[\u30A0-\u30FF]+|[\u4E00-\u9FFF]+|[a-zA-Z0-9]+|[^\s\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFFa-zA-Z0-9])'
        return [m.group(0) for m in re.finditer(pattern, sent) if m.group(0).strip()]
    return sent.split()

def get_clean_phonetics(word, lang_code="en"):
    res = {"us_text": "", "uk_text": "", "us_audio": "", "uk_audio": ""}
    if lang_code != "en" or not word: return res
    try:
        safe_word = requests.utils.quote(word, safe="")
        r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{safe_word}", timeout=4)
        if r.status_code != 200: return res
        data = r.json()
        if not isinstance(data, list) or not data: return res
        phonetics = data[0].get("phonetics", []) or []
        for p in phonetics:
            audio_url = (p.get("audio") or "").lower()
            text = (p.get("text") or "").strip().strip("/")
            original_audio = p.get("audio", "") or ""
            if "-us.mp3" in audio_url and not res["us_audio"]: res["us_text"], res["us_audio"] = text, original_audio
            elif "-uk.mp3" in audio_url and not res["uk_audio"]: res["uk_text"], res["uk_audio"] = text, original_audio
        for p in phonetics:
            text = (p.get("text") or "").strip().strip("/")
            audio_url = p.get("audio", "") or ""
            if not res["us_text"] and text: res["us_text"] = text
            if not res["us_audio"] and audio_url: res["us_audio"] = audio_url
            if res["us_text"] and res["us_audio"]: break
    except Exception: pass
    return res

def clean_phonetic(value): return (value or "").strip().strip("/").strip()

def format_phonetics(us_text, uk_text):
    us_text = clean_phonetic(us_text); uk_text = clean_phonetic(uk_text)
    if us_text and uk_text and us_text != uk_text: return f"美 /{us_text}/　英 /{uk_text}/"
    if us_text: return f"美 /{us_text}/"
    if uk_text: return f"英 /{uk_text}/"
    return ""

def set_audio(audio, slot, autoplay=False):
    players = st.session_state.get("audio_players", {})
    if slot not in players: players[slot] = {"bytes": b"", "ts": 0, "autoplay": False}
    players[slot] = {"bytes": audio or b"", "ts": time.time_ns(), "autoplay": bool(autoplay)}
    st.session_state.audio_players = players

def play_audio(audio, slot="word", autoplay=False): set_audio(audio, slot=slot, autoplay=autoplay)

def render_audio(slot):
    players = st.session_state.get("audio_players", {})
    player = players.get(slot, {})
    audio = player.get("bytes", b"")
    if not audio: return
    b64 = base64.b64encode(audio).decode("utf-8")
    autoplay = bool(player.get("autoplay", False))
    auto_attr = "autoplay" if autoplay else ""
    ts = player.get("ts", 0)
    js_trigger = ""
    if autoplay:
        js_trigger = f"""
        <script>
            setTimeout(function() {{
                var aud = document.getElementById("aud_{slot}");
                if (aud) {{
                    var playPromise = aud.play();
                    if (playPromise !== undefined) {{
                        playPromise.catch(function(error) {{ console.log("Autoplay prevented:", error); }});
                    }}
                }}
            }}, 100);
        </script>
        """
    components.html(
        f"""
        <audio id="aud_{slot}" {auto_attr} controls playsinline style="width:100%;">
            <source src="data:audio/mpeg;base64,{b64}#t={ts}" type="audio/mpeg">
        </audio>
        {js_trigger}
        """, height=65,
    )
    if autoplay: players[slot]["autoplay"] = False; st.session_state.audio_players = players

def sentence_html(sent, selected):
    if not selected: return f"<div class='sent-box'>{html.escape(sent)}</div>"
    out = []
    for tok in re.split(r"(\s+)", sent):
        if not tok: continue
        if tok.isspace(): out.append(tok); continue
        clean = re.sub(r"[^\w'-]", "", tok).lower()
        out.append(f"<span class='hl'>{html.escape(tok)}</span>" if clean and clean == selected else html.escape(tok))
    return f"<div class='sent-box'>{''.join(out)}</div>"

def parse_json_object(text):
    if not text or not text.strip(): raise ValueError("模型没有返回内容")
    content = re.sub(r"^\s*```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    content = re.sub(r"\s*```\s*$", "", content)
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict): return parsed
    except json.JSONDecodeError: pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(content):
        if char != "{": continue
        try:
            parsed, _ = decoder.raw_decode(content[index:])
            if isinstance(parsed, dict): return parsed
        except json.JSONDecodeError: continue
    raise ValueError("模型返回内容不是有效的 JSON 对象")

def make_word_prompt(lang_code, context_str):
    schema = {
        "lemma": "原形", "pronunciation": "日语假名或法语 IPA；英语留空",
        "in_context": "文中释义(带词性)", "other_meanings": "其他释义",
        "forms": ["变形词"], "examples": [{"text": "例句", "translation": "翻译"}],
    }
    language_name = {"en": "英语", "ja": "日语", "fr": "法语"}.get(lang_code, "外语")
    pronunciation_note = {
        "en": "英语 pronunciation 留空", "ja": "pronunciation 提供假名读音", "fr": "pronunciation 提供 IPA",
    }.get(lang_code, "")
    return f"""你是精通{language_name}的语言教师。{context_str}
只输出合法 JSON，不要 Markdown 代码围栏。
{schema} 数据类型必须严格遵循。
- lemma 原形。
- in_context 语境释义并注明词性。
- forms 常见变形数组，没有则 []。
- examples 对象数组，含 text 和 translation，没有则 []。
- {pronunciation_note}
- 只返回 JSON。"""

def prepare_word(word, autoplay=False):
    word = (word or "").strip()
    ph = get_clean_phonetics(word, lang_code)
    st.session_state.us_phonetic = clean_phonetic(ph.get("us_text"))
    st.session_state.uk_phonetic = clean_phonetic(ph.get("uk_text"))
    st.session_state.us_audio = download_audio(ph.get("us_audio"))
    st.session_state.uk_audio = download_audio(ph.get("uk_audio"))
    default_audio = st.session_state.us_audio or st.session_state.uk_audio or make_audio(word, lang_code, slow=st.session_state.slow_mode)
    st.session_state.word_audio = default_audio
    set_audio(default_audio, "detail", autoplay=autoplay)

def normalize_text_list(value):
    if value is None: return []
    if isinstance(value, str): return [value.strip()] if value.strip() else []
    if not isinstance(value, list): return []
    return [str(item).strip() for item in value if str(item).strip()]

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
                st.session_state.selected_word = clean_search
                st.session_state.current_word = clean_search
                st.session_state.word_index = -1
                st.session_state.word_info = ""
                st.session_state.word_data = None
                prepare_word(clean_search, autoplay=False)
                st.session_state.last_view = st.session_state.view
                st.session_state.view = "detail"
                st.rerun()

# ================= 视图 0：初始语言选择页 =================
if st.session_state.view == "start":
    st.info("欢迎使用，请先选择你要学习的外语。选定后进入专属页面。")
    lang_option = st.radio("选择语言", list(LANG_DICT.keys()))
    if st.button("🔒 锁定并进入", use_container_width=True, type="primary"):
        st.session_state.current_lang = lang_option
        st.session_state.view = "input"
        save_state_to_url() 
        st.rerun()

# ================= 视图 1：输入页 =================
elif st.session_state.view == "input":
    st.success(f"当前语言：{st.session_state.current_lang}")
    c1, c2 = st.columns([1, 1])
    if c1.button("🔄 切换语言", use_container_width=True):
        st.session_state.view = "start"; st.rerun()
    if c2.button("🔍 独立查词", use_container_width=True):
        st.session_state.last_view = "input"; st.session_state.view = "lookup"; st.rerun()

    raw_text = st.text_area("粘贴外语文本", height=200, value=st.session_state.raw_text)
    st.session_state.raw_text = raw_text
    if st.button("开始逐句精听", use_container_width=True, type="primary", key="in_start"):
        sents = re.split(r"(?<=[.!?])\s*|\n+", raw_text.strip())
        sents = [p.strip() for p in sents if p.strip()]
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.view = "reading"
            st.session_state.selected_word = ""
            st.session_state.word_index = -1
            st.session_state.unlocked_words = set()
            set_audio(make_audio(sents[0], lang_code, slow=st.session_state.slow_mode), "sentence", autoplay=False)
            save_state_to_url()
            st.rerun()
        else: st.warning("请先输入要精听的外语文本。")

# ================= 视图 2：阅读页 =================
elif st.session_state.view == "reading":
    if not st.session_state.sentences: st.session_state.view = "input"; st.rerun()

    col_back, col_lookup = st.columns([1, 1])
    if col_back.button("⬅️ 导入", use_container_width=True, key="rd_back"):
        st.session_state.view = "input"; st.session_state.selected_word = ""; st.rerun()
    if col_lookup.button("🔍 查词", use_container_width=True):
        st.session_state.last_view = "reading"; st.session_state.view = "lookup"; st.rerun()

    mode_options = ["🎧 倾听模式", "📖 精读模式"]
    current_mode_idx = 0 if st.session_state.read_mode == "listening" else 1
    selected_mode = st.radio("学习模式", mode_options, index=current_mode_idx, horizontal=True, label_visibility="collapsed")
    
    if st.session_state.read_mode != ("listening" if "倾听" in selected_mode else "intensive"):
        st.session_state.read_mode = "listening" if "倾听" in selected_mode else "intensive"
        save_state_to_url()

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
            set_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code, slow=st.session_state.slow_mode), "sentence", autoplay=True)
            save_state_to_url()
            st.rerun()

    sent = st.session_state.sentences[st.session_state.idx]
    words = get_words(sent, lang_code)

    if st.button("🔊 播放当前整句", use_container_width=True, type="primary", key="rd_play_current_sentence"):
        play_audio(make_audio(sent, lang_code, slow=st.session_state.slow_mode), slot="sentence", autoplay=True); st.rerun()

    c_slow, _ = st.columns(2)
    st.session_state.slow_mode = c_slow.toggle("🐢 慢速朗读", value=st.session_state.slow_mode, key="rd_slow")

    if st.session_state.read_mode == "listening":
        c_blind, c_unlock = st.columns([1, 2])
        st.session_state.blind_mode = c_blind.toggle("🧩 盲听", value=st.session_state.blind_mode, key="rd_blind")
        if st.button("👁️ 一键翻开本句所有单词", use_container_width=True, key=f"unlock_all_{st.session_state.idx}"):
            for i in range(len(words)): st.session_state.unlocked_words.add(i)
            st.rerun()

        if st.session_state.blind_mode:
            st.markdown("<div style='color:#999; font-style:italic; padding: 10px 0;'>🙈 已开启盲听，请点击下方白块</div>", unsafe_allow_html=True)
        else:
            st.markdown(sentence_html(sent, st.session_state.get("selected_word", "")), unsafe_allow_html=True)

        with st.container(key="word_grid"):
            cols = st.columns(3)
            for i, w in enumerate(words):
                clean = re.sub(r"[^\w'-]", "", w, flags=re.UNICODE).lower()
                is_selected = clean == st.session_state.get("selected_word", "")
                is_unlocked = i in st.session_state.unlocked_words
                show_word = (not st.session_state.blind_mode) or is_unlocked
                btn_label = w if show_word else "⬜"
                btn_type = "primary" if is_selected else "secondary"

                with cols[i % 3]:
                    if st.button(btn_label, key=f"wd_{st.session_state.idx}_{i}", use_container_width=True, type=btn_type):
                        if not show_word:
                            st.session_state.unlocked_words.add(i); st.rerun()
                        else:
                            st.session_state.selected_word = clean; st.session_state.current_word = clean
                            st.session_state.word_index = i; st.session_state.word_info = ""; st.session_state.word_data = None
                            ph = get_clean_phonetics(clean, lang_code)
                            st.session_state.us_phonetic = clean_phonetic(ph.get("us_text"))
                            st.session_state.uk_phonetic = clean_phonetic(ph.get("uk_text"))
                            st.session_state.us_audio = download_audio(ph.get("us_audio"))
                            st.session_state.uk_audio = download_audio(ph.get("uk_audio"))
                            st.session_state.word_audio = st.session_state.us_audio or st.session_state.uk_audio or make_audio(clean, lang_code, slow=st.session_state.slow_mode)
                            play_audio(st.session_state.word_audio, slot="word", autoplay=True); st.rerun()

    elif st.session_state.read_mode == "intensive":
        with st.container(key="word_grid_intensive"):
            for i, w in enumerate(words):
                clean = re.sub(r"[^\w'-]", "", w, flags=re.UNICODE).lower()
                is_selected = clean == st.session_state.get("selected_word", "")
                btn_type = "primary" if is_selected else "secondary"
                if st.button(w, key=f"wd_int_{st.session_state.idx}_{i}", type=btn_type):
                    if clean:
                        st.session_state.selected_word = clean; st.session_state.current_word = clean
                        st.session_state.word_index = i; st.session_state.word_info = ""; st.session_state.word_data = None
                        ph = get_clean_phonetics(clean, lang_code)
                        st.session_state.us_phonetic = clean_phonetic(ph.get("us_text"))
                        st.session_state.uk_phonetic = clean_phonetic(ph.get("uk_text"))
                        st.session_state.us_audio = download_audio(ph.get("us_audio"))
                        st.session_state.uk_audio = download_audio(ph.get("uk_audio"))
                        st.session_state.word_audio = st.session_state.us_audio or st.session_state.uk_audio or make_audio(clean, lang_code, slow=st.session_state.slow_mode)
                        play_audio(st.session_state.word_audio, slot="word", autoplay=True); st.rerun()

    render_audio("sentence")

    if st.session_state.get("selected_word"):
        sel_word = st.session_state.selected_word; wi = st.session_state.get("word_index", -1)
        phonetic_line = format_phonetics(st.session_state.us_phonetic, st.session_state.uk_phonetic)
        if phonetic_line:
            st.markdown(f"**已选：{html.escape(sel_word)}** <span style='color:#666;font-size:0.9rem;'>{html.escape(phonetic_line)}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**已选：{html.escape(sel_word)}**")
        render_audio("word")

        has_diff_uk = (lang_code == "en") and (bool(st.session_state.uk_audio and st.session_state.uk_audio != st.session_state.us_audio) or bool(st.session_state.uk_phonetic and st.session_state.us_phonetic and st.session_state.uk_phonetic != st.session_state.us_phonetic))
        
        ob1, ob2, ob3 = st.columns(3)
        with ob1:
            btn_label = "🔊 美音/默认" if lang_code == "en" else "🔊 播放发音"
            if st.button(btn_label, use_container_width=True, key=f"rd_us_{wi}"):
                play_audio(st.session_state.word_audio, slot="word", autoplay=True); st.rerun()
        with ob2:
            if has_diff_uk:
                if st.button("🇬🇧 英音", use_container_width=True, key=f"rd_uk_{wi}"):
                    play_audio(st.session_state.uk_audio or make_audio(sel_word, "en", slow=st.session_state.slow_mode), slot="word", autoplay=True); st.rerun()
        with ob3:
            if st.button("🔍 查看详情", use_container_width=True, type="primary", key=f"rd_d_{wi}"):
                st.session_state.last_view = "reading"; st.session_state.word_info = ""; st.session_state.word_data = None
                prepare_word(sel_word, autoplay=True); st.session_state.view = "detail"; st.rerun()

    st.divider()
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 重播整句", use_container_width=True, key="rd_sent_play"):
        play_audio(make_audio(sent, lang_code, slow=st.session_state.slow_mode), slot="sentence", autoplay=True); st.rerun()
    if c2.button("⬅️ 上一句", disabled=(st.session_state.idx == 0), use_container_width=True, key=f"rd_prev_{st.session_state.idx}"):
        st.session_state.idx -= 1; st.session_state.selected_word = ""; st.session_state.word_index = -1; st.session_state.unlocked_words = set()
        save_state_to_url()
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code, slow=st.session_state.slow_mode), slot="sentence", autoplay=True); st.rerun()
    if c3.button("下一句 ▶️", disabled=(st.session_state.idx >= len(st.session_state.sentences) - 1), use_container_width=True, key=f"rd_next_{st.session_state.idx}"):
        st.session_state.idx += 1; st.session_state.selected_word = ""; st.session_state.word_index = -1; st.session_state.unlocked_words = set()
        save_state_to_url()
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code, slow=st.session_state.slow_mode), slot="sentence", autoplay=True); st.rerun()

    st.write("---")
    st_col1, st_col2 = st.columns(2)
    if st_col1.button("🌐 句子翻译", use_container_width=True) and client:
        with st.spinner("翻译中..."):
            prompt = f"将以下{lang_name}句子翻译为中文，只输出翻译结果：'{sent}'"
            text, err = ask_model(prompt, max_tokens=1000)
            st.session_state.parse_trans = text if text else f"错误：{err}"
    if st_col2.button("🗣️ 读法解析", use_container_width=True) and client:
        with st.spinner("分析中..."):
            if lang_code == "ja":
                prompt = f"请分析日语句子：'{sent}'。请只输出两行，不要废话：\n1. 核心语法与助词：\n2. 声调建议（哪里高哪里低）："
            elif lang_code == "en":
                prompt = f"请分析英语句子：'{sent}'。请只输出两行，不要废话：\n1. 连读/弱读现象：\n2. 意群停顿："
            elif lang_code == "fr":
                prompt = f"请分析法语句子：'{sent}'。请只输出两行，不要废话：\n1. 联诵/连音现象：\n2. 意群停顿："
            else:
                prompt = f"请分析句子：'{sent}'。"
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
            st.session_state.selected_word = clean_search; st.session_state.current_word = clean_search
            st.session_state.word_index = -1; st.session_state.word_info = ""; st.session_state.word_data = None
            prepare_word(clean_search, autoplay=False)
            st.session_state.last_view = "lookup"; st.session_state.view = "detail"; st.rerun()

# ================= 视图 3：查词详情页 =================
elif st.session_state.view == "detail":
    components.html("<script>window.parent.scrollTo({top: 0, behavior: 'smooth'});</script>", height=0, width=0)
    back_label = "⬅️ 返回阅读" if st.session_state.last_view == "reading" else "⬅️ 返回"
    st.button(back_label, key="dt_back", on_click=lambda: st.session_state.update(view=st.session_state.last_view))

    word = st.session_state.current_word or st.session_state.selected_word
    phonetic_line = format_phonetics(st.session_state.us_phonetic, st.session_state.uk_phonetic)
    title_html = f"## {html.escape(word)}"
    if phonetic_line: title_html += f" <span style='font-size:18px;color:gray;'>{html.escape(phonetic_line)}</span>"
    st.markdown(title_html, unsafe_allow_html=True)

    render_audio("detail")
    if lang_code == "en" and st.session_state.uk_audio and st.session_state.uk_audio != st.session_state.us_audio:
        if st.button("切换听英式发音", key="dt_play_uk"):
            play_audio(st.session_state.uk_audio, slot="detail", autoplay=True); st.rerun()

    st.divider()

    if st.session_state.word_data is None and not st.session_state.word_info:
        if client:
            with st.spinner("AI 正在结合语境分析..."):
                # 核心修复：独立查词绝不传上下文，防止 AI 胡编“文中释义”
                if st.session_state.last_view == "lookup" or not st.session_state.sentences:
                    context_str = f"用户独立查询了单词 '{word}'（无上下文）。请严格只输出单词本身的释义，不要提什么‘文中释义’。"
                else:
                    sent = st.session_state.sentences[st.session_state.idx]
                    context_str = f"用户在句子 '{sent}' 中点击了 '{word}'。"
                    
                prompt = make_word_prompt(lang_code, context_str)
                text, err = ask_model(prompt, max_tokens=3000, temperature=0.1)
                if text:
                    try: st.session_state.word_data = parse_json_object(text)
                    except (ValueError, TypeError) as e: st.session_state.word_info = f"词条解析失败：{e}\n\n原始返回：\n{text}"
                else: st.session_state.word_info = f"查询失败：{err}"
        else: st.session_state.word_info = "未配置 API_KEY。"

    data = st.session_state.word_data
    if isinstance(data, dict):
        lemma = str(data.get("lemma") or word).strip()
        in_context = str(data.get("in_context") or "").strip()
        pronunciation = str(data.get("pronunciation") or "").strip()
        other_meanings = normalize_text_list(data.get("other_meanings"))
        forms = normalize_text_list(data.get("forms"))
        examples = data.get("examples", [])

        if lang_code in ("ja", "fr") and pronunciation:
            st.markdown(f"**{'假名读音' if lang_code == 'ja' else 'IPA'}：** {pronunciation}")
        st.markdown(f"**原形：** {lemma}")
        
        # 独立查词不显示“文中释义”
        if in_context and st.session_state.last_view != "lookup": 
            st.markdown(f"**文中释义：** {in_context}")
            
        if other_meanings:
            st.markdown("**释义：**" if st.session_state.last_view == "lookup" else "**其他释义：**")
            for meaning in other_meanings: st.write(f"- {meaning}")

        st.markdown("### 常见变形")
        valid_forms = [form for form in forms if form.strip().lower() not in {"无", "none", "n/a", lemma.lower()}]
        if valid_forms:
            form_cols = st.columns(3)
            for idx_def, form in enumerate(valid_forms):
                with form_cols[idx_def % 3]:
                    if st.button(form, key=f"def_{uuid.uuid5(uuid.NAMESPACE_URL, word).hex}_{idx_def}", use_container_width=True):
                        new_word = form.strip()
                        st.session_state.current_word = new_word; st.session_state.selected_word = new_word.lower()
                        st.session_state.word_index = -1; st.session_state.word_info = ""; st.session_state.word_data = None
                        prepare_word(new_word, autoplay=True); st.rerun()
        else: st.caption("无常用变形")

        st.markdown("### 常用例句")
        valid_examples = []
        if isinstance(examples, list):
            for item in examples:
                if isinstance(item, dict) and item.get("text"): valid_examples.append((str(item.get("text")).strip(), str(item.get("translation") or "").strip()))
                elif isinstance(item, str) and item.strip(): valid_examples.append((item.strip(), ""))

        if valid_examples:
            for index, (example_text, translation) in enumerate(valid_examples):
                st.write(example_text)
                if translation: st.caption(f"译文：{translation}")
                if st.button("🔊 朗读此例句", key=f"play_example_{index}"):
                    play_audio(make_audio(example_text, lang_code, slow=st.session_state.slow_mode), slot="example", autoplay=True); st.rerun()
            render_audio("example")
        else: st.caption("暂无例句")
    elif st.session_state.word_info:
        st.warning(st.session_state.word_info)
