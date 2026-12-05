import streamlit as st
import re
import io
import html
import base64
import requests
import time
import json
import hashlib
import uuid
from gtts import gTTS
from openai import OpenAI
import streamlit.components.v1 as components
import extra_streamlit_components as stx
 
# ================= 🌟 模型配置区（只改这一处即可） =================
# 模型名必须是魔搭 API-Inference 免费清单里的 ID（GET /v1/models 可查）
MODEL_NAME = "Qwen/Qwen3.8-27B"
 
# 自动降级备选：按顺序尝试，不在清单里的会被自动跳过
MODEL_FALLBACKS = [
    "Qwen/Qwen3.5-397B-A17B",
    "Qwen/Qwen3.8-Flash-Next",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "ZhipuAI/GLM-4.7-Flash",
]
BASE_URL = "https://api-inference.modelscope.cn/v1"
# ==================================================================
 
# ================= 1. 页面配置与初始化 =================
st.set_page_config(page_title="智能外语阅读与精听", layout="centered")
st.markdown("""
<style>
/* 整句文本 */
.sent-box { font-size: 1.3rem; line-height: 1.9; padding: 4px 0 10px 0; word-break: break-word; }
/* 单词区：横向排列、自动换行、顺序保持 */
.st-key-words div[data-testid="stButton"] { display: inline-block; width: auto !important; margin: 2px 4px 2px 0; }
.st-key-words button { padding: 2px 12px !important; min-height: 34px !important; font-size: 1rem; }
/* 选中词改为蓝色高亮 */
.st-key-words button[kind="primary"],
.st-key-words button[data-testid="baseButton-primary"] {
    background-color: #2563eb !important; border-color: #2563eb !important; color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)
st.title("🎧 智能外语精听")
 
@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url=BASE_URL,
                      timeout=90, max_retries=1)
    except Exception:
        return None
 
client = get_client()
cookie_manager = stx.CookieManager()
 
# 状态初始化
default_states = {
    "view": "input", # 页面层级：input（输入）, reading（阅读）, detail（详情）
    "sentences": [],
    "idx": 0,
    "audio_bytes": b"",
    "audio_ts": 0,
    "autoplay": False,
    "word_info": "",
    "current_word": "",
    "selected_word": "", # 阅读页高亮词
    "us_phonetic": "",
    "uk_phonetic": "",
    "is_locked": False,
    "vocab": [],
    "sync_code": "",
    "raw_text": "",
    "current_lang": "英语 (English)",
    "model_chain": [],
    "model_pos": 0,
    "model_note": "",
    "degraded_note": "",
}
for k, v in default_states.items():
    if k not in st.session_state:
        st.session_state[k] = v
 
# 恢复本地缓存进度 (防退出丢失)
if not st.session_state.vocab and cookie_manager.get(cookie="my_vocab"):
    try: st.session_state.vocab = json.loads(cookie_manager.get(cookie="my_vocab"))
    except: pass
if not st.session_state.raw_text and cookie_manager.get(cookie="my_raw_text"):
    st.session_state.raw_text = cookie_manager.get(cookie="my_raw_text")
    try:
        st.session_state.sentences = json.loads(cookie_manager.get(cookie="my_sentences") or "[]")
        st.session_state.idx = int(cookie_manager.get(cookie="my_idx") or 0)
    except Exception:
        st.session_state.sentences, st.session_state.idx = [], 0
    if st.session_state.sentences: st.session_state.view = "reading"
 
# ================= 2. 模型可用性与自动降级 =================
@st.cache_data(ttl=1800, show_spinner=False)
def list_free_models():
    """拉取当前免费模型清单，失败返回空列表。"""
    try:
        r = requests.get(f"{BASE_URL}/models", timeout=10)
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]
    except Exception:
        return []
 
def build_chain():
    """按 首选 → 备选 顺序，只保留当前清单里真实存在的模型。"""
    models = list_free_models()
    pref, seen = [], set()
    for m in [MODEL_NAME] + MODEL_FALLBACKS:
        if m and m not in seen:
            seen.add(m)
            pref.append(m)
    if not models:
        return [MODEL_NAME], "⚠️ 无法获取免费模型清单（网络或接口异常），仍按配置模型请求。"
    alive = [m for m in pref if m in models]
    if not alive:
        return [MODEL_NAME], "⚠️ 配置的模型与全部备选都不在当前清单内，请求大概率失败。"
    if MODEL_NAME not in models:
        return alive, f"⚠️ `{MODEL_NAME}` 已不在免费清单，本次自动改用 `{alive[0]}`。"
    return alive, ""
 
def current_model():
    chain = st.session_state.get("model_chain") or [MODEL_NAME]
    pos = min(st.session_state.get("model_pos", 0), len(chain) - 1)
    return chain[pos]
 
def is_model_missing(low_msg):
    return any(k in low_msg for k in (
        "404", "model not found", "does not exist", "no such model", "invalid model", "unknown model"))
 
def explain_error(msg):
    low = msg.lower()
    if "401" in msg or "authentication" in low or "invalid api key" in low:
        return "鉴权失败：检查 secrets.toml 里的 API_KEY 是否为魔搭 SDK Token。"
    if is_model_missing(low):
        return "模型不存在或未开放免费推理，检查 MODEL_NAME 是否在 /v1/models 清单内。"
    if "429" in msg or "rate limit" in low or "quota" in low:
        return f"触发限额或限流，稍后再试。原始信息：{msg}"
    if "timeout" in low or "timed out" in low or "connection" in low:
        return "请求超时或连接失败，网络不稳或模型排队。"
    return msg
 
def ask_model(prompt, max_tokens=3000, temperature=0.1):
    """统一调用入口：模型不可用时自动切下一个备选，返回 (文本, 错误信息)。"""
    if not client:
        return None, "未配置 API_KEY。"
 
    chain = st.session_state.get("model_chain") or [MODEL_NAME]
    start = min(st.session_state.get("model_pos", 0), len(chain) - 1)
    last_err = ""
 
    for pos in range(start, len(chain)):
        model = chain[pos]
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            msg = str(e)
            last_err = explain_error(msg)
            if is_model_missing(msg.lower()):
                st.session_state["model_pos"] = pos + 1
                if pos + 1 < len(chain):
                    st.session_state["degraded_note"] = f"`{model}` 已不可用，已自动切到 `{chain[pos + 1]}`。"
                continue
            return None, last_err
 
        # 这次成功了，记住这个位置，后续直接用
        st.session_state["model_pos"] = pos
        try:
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            if text:
                return text, None
            if getattr(choice, "finish_reason", None) == "length":
                return None, f"输出被截断：思考过程耗尽了 {max_tokens} tokens，把 max_tokens 提到 5000 再试。"
            return None, f"模型返回空内容（finish_reason={getattr(choice, 'finish_reason', 'unknown')}）。"
        except Exception as e:
            return None, f"解析返回失败：{e}"
 
    return None, f"全部备选模型都不可用，最后一个错误：{last_err}"
 
# ================= 3. 基础工具函数 =================
def make_audio(text, lang_code="en"):
    try:
        tts = gTTS(text=text, lang=lang_code)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except: return b""
 
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    return [p.strip() for p in parts if p.strip()]
 
def get_clean_phonetics(word):
    res_data = {"us_text": "", "uk_text": "", "audio": ""}
    try:
        res = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=3)
        if res.status_code == 200:
            phonetics = res.json()[0].get('phonetics', [])
            for p in phonetics:
                a, t = p.get('audio', ''), p.get('text', '')
                t = t.strip("/") # 清洗可能自带的斜杠
                if '-us.mp3' in a: res_data["us_text"], res_data["audio"] = t, res_data["audio"] or a
                elif '-uk.mp3' in a: res_data["uk_text"], res_data["audio"] = t, res_data["audio"] or a
            if not res_data["audio"] and phonetics:
                res_data["audio"] = phonetics[0].get('audio', '')
                res_data["us_text"] = phonetics[0].get('text', '').strip("/")
    except: pass
    return res_data
 
def play_audio(audio):
    """每次播放都刷新时间戳，保证同一个词重复点击也能重新发声。"""
    st.session_state.audio_bytes = audio
    st.session_state.audio_ts = int(time.time() * 1000)
    st.session_state.autoplay = True
    st.rerun()
 
def render_audio(autoplay=False):
    if not st.session_state.audio_bytes: return
    b64 = base64.b64encode(st.session_state.audio_bytes).decode("utf-8")
    auto = "autoplay" if autoplay else ""
    # 加时间戳，避免浏览器把同一段音频当成缓存不重播
    ts = st.session_state.get("audio_ts", 0)
    components.html(f'<audio {auto} controls style="width:100%;"><source src="data:audio/mp3;base64,{b64}#t={ts}"></audio>', height=60)
    st.session_state.autoplay = False
 
# 云端同步
def save_to_cloud(sync_code, data):
    if not sync_code: return
    blob_url = f"https://jsonblob.com/api/jsonBlob/{hashlib.md5(sync_code.encode()).hexdigest()[:10]}"
    try:
        res = requests.get(blob_url)
        if res.status_code == 200: requests.put(blob_url, json=data)
        else: requests.post("https://jsonblob.com/api/jsonBlob", json=data)
    except: pass
 
def load_from_cloud(sync_code):
    if not sync_code: return None
    blob_url = f"https://jsonblob.com/api/jsonBlob/{hashlib.md5(sync_code.encode()).hexdigest()[:10]}"
    try:
        res = requests.get(blob_url)
        if res.status_code == 200: return res.json()
    except: pass
    return None
 
# ---- 计算降级链（每次 rerun 只查一次清单，缓存 30 分钟）----
st.session_state["model_chain"], st.session_state["model_note"] = build_chain()
 
# ================= 4. 侧边栏 =================
with st.sidebar:
    dn = st.session_state.pop("degraded_note", "")
    chain_len = len(st.session_state.get("model_chain") or [])
    st.caption(f"🧠 当前模型：`{current_model()}`（备选 {max(chain_len - 1, 0)} 个）")
    if dn:
        st.warning(dn)
    elif st.session_state.get("model_note"):
        st.warning(st.session_state["model_note"])
 
    with st.expander("☁️ 跨设备同步 (可选)"):
        if not st.session_state.sync_code:
            if st.button("生成专属同步码"):
                st.session_state.sync_code = uuid.uuid4().hex[:8]
                st.rerun()
        if st.session_state.sync_code:
            st.success(f"同步码：`{st.session_state.sync_code}`")
            col1, col2 = st.columns(2)
            if col1.button("⬆️ 上传", use_container_width=True):
                save_to_cloud(st.session_state.sync_code, {
                    "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                    "sentences": st.session_state.sentences, "idx": st.session_state.idx
                })
                st.success("已上传")
            if col2.button("⬇️ 下载", use_container_width=True):
                cloud_data = load_from_cloud(st.session_state.sync_code)
                if cloud_data and isinstance(cloud_data, dict):
                    st.session_state.vocab = cloud_data.get("vocab", [])
                    st.session_state.raw_text = cloud_data.get("raw_text", "")
                    st.session_state.sentences = cloud_data.get("sentences", [])
                    st.session_state.idx = cloud_data.get("idx", 0)
                    st.success("同步成功")
                    st.rerun()
 
    st.divider()
    st.header("📖 我的生词本")
    if not st.session_state.vocab:
        st.caption("暂无生词。查词详情页可收藏。")
    else:
        for i, v in enumerate(reversed(st.session_state.vocab)):
            with st.expander(f"⭐ {v['word']}"):
                st.caption(v['info'].replace("\n", " "))
                if st.button("🗑️ 删除", key=f"del_{i}"):
                    st.session_state.vocab.remove(v)
                    cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False))
                    st.rerun()
 
# ================= 5. 视图 1：输入页 =================
if st.session_state.view == "input":
    lang_option = st.selectbox("选择语言", ["英语 (English)", "日语 (日本語)", "法语 (Français)"])
    st.session_state.current_lang = lang_option
    lang_code = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}[lang_option]
 
    raw_text = st.text_area("粘贴外语文本", height=200, value=st.session_state.raw_text)
    st.session_state.raw_text = raw_text
 
    if st.button("开始逐句精听", use_container_width=True, type="primary"):
        sents = split_sentences(raw_text)
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.view = "reading"
            st.session_state.selected_word = ""
            st.session_state.word_info = ""
            st.session_state.audio_bytes = make_audio(sents[0], lang_code)
            st.session_state.audio_ts = int(time.time() * 1000)
            st.session_state.autoplay = True
            # 保存本地缓存
            cookie_manager.set("my_raw_text", raw_text)
            cookie_manager.set("my_sentences", json.dumps(sents))
            cookie_manager.set("my_idx", "0")
            st.rerun()
 
# ================= 6. 视图 2：阅读页 =================
elif st.session_state.view == "reading":
    lang_name = st.session_state.current_lang.split(" ")[0]
    lang_code = {"英语": "en", "日语": "ja", "法语": "fr"}[lang_name]
 
    # 顶部控制
    col_back, col_lock = st.columns([1, 2])
    if col_back.button("⬅️ 重新导入", use_container_width=True):
        st.session_state.view = "input"
        st.session_state.selected_word = ""
        st.rerun()
    st.session_state.is_locked = col_lock.toggle("🔒 锁定文本", value=True)
 
    sent = st.session_state.sentences[st.session_state.idx]
    st.progress((st.session_state.idx + 1) / len(st.session_state.sentences))
    st.caption(f"第 {st.session_state.idx + 1} / {len(st.session_state.sentences)} 句")
 
    # ---- 整句文本（先让句子可见）----
    st.markdown(f"<div class='sent-box'>{html.escape(sent)}</div>", unsafe_allow_html=True)
 
    # ---- 选中词的快捷操作条（紧贴句子下方，不用滚到页面底部）----
    if st.session_state.get("selected_word"):
        sel = st.session_state.selected_word
        us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
        uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
        ph_bits = [x for x in [f"美 {us_p}" if us_p else "", f"英 {uk_p}" if uk_p else ""] if x]
        st.markdown(
            f"**已选：{sel}**"
            + (f" <span style='color:#666;font-size:0.9rem;'>{'  '.join(ph_bits)}</span>" if ph_bits else ""),
            unsafe_allow_html=True,
        )
        qa1, qa2 = st.columns(2)
        if qa1.button("🔊 再听一次", use_container_width=True, key="sel_replay"):
            play_audio(make_audio(sel, lang_code))
        if qa2.button("🔍 查看详细解析", use_container_width=True, type="primary", key="sel_detail"):
            st.session_state.view = "detail"
            st.rerun()
 
    # ---- 单词区：横向排布、保持原顺序 ----
    words = sent.split()
    with st.container(key="words"):
        for i, w in enumerate(words):
            clean_w = re.sub(r'[^\w\'-]', '', w).lower()
            is_selected = (clean_w == st.session_state.get("selected_word", ""))
            if st.button(w, key=f"btn_{st.session_state.idx}_{i}",
                         type="primary" if is_selected else "secondary"):
                st.session_state.current_word = clean_w
                st.session_state.selected_word = clean_w
                st.session_state.word_info = ""
 
                if lang_code == "en":
                    ph = get_clean_phonetics(clean_w)
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                    if ph["audio"]:
                        try:
                            audio = requests.get(ph["audio"], timeout=5).content
                        except Exception:
                            audio = make_audio(w, lang_code)
                    else:
                        audio = make_audio(w, lang_code)
                else:
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = "", ""
                    audio = make_audio(w, lang_code)
 
                play_audio(audio)
 
    st.divider()
 
    # 播放器
    render_audio(autoplay=st.session_state.autoplay)
 
    # 底部控制
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 重播整句", use_container_width=True):
        play_audio(make_audio(sent, lang_code))
    if c2.button("⬅️ 上一句", disabled=(st.session_state.idx == 0), use_container_width=True):
        st.session_state.idx -= 1
        st.session_state.selected_word = ""
        cookie_manager.set("my_idx", str(st.session_state.idx))
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code))
    if c3.button("下一句 ▶️", disabled=(st.session_state.idx >= len(st.session_state.sentences) - 1), use_container_width=True):
        st.session_state.idx += 1
        st.session_state.selected_word = ""
        cookie_manager.set("my_idx", str(st.session_state.idx))
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code))
 
    # 整句解析
    with st.expander("🗣️ 本句读法解析 (连读/弱读/翻译)"):
        if st.button("生成解析"):
            if client:
                with st.spinner("分析中..."):
                    prompt = f"请分析英文句子：'{sent}'。请直接输出：\n1. 发音技巧（连读、弱读等）\n2. 意群停顿\n3. 中文翻译\n要求极简，直接给结果，不要废话。"
                    text, err = ask_model(prompt, max_tokens=3000)
                    if text:
                        st.markdown(text)
                    else:
                        st.error(f"解析失败：{err}")
            else:
                st.error("未配置 API_KEY。")
 
# ================= 7. 视图 3：查词详情页 =================
elif st.session_state.view == "detail":
    st.button("⬅️ 返回阅读", on_click=lambda: st.session_state.update(view="reading"))
 
    word = st.session_state.current_word
    us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
    uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
 
    # 净化音标显示
    p_str = ""
    if us_p and uk_p: p_str = f"美 {us_p}  英 {uk_p}"
    elif us_p: p_str = f"美 {us_p}"
    elif uk_p: p_str = f"英 {uk_p}"
 
    st.markdown(f"## {word} <span style='font-size:18px; color:gray;'>{p_str}</span>", unsafe_allow_html=True)
 
    render_audio()
 
    st.divider()
 
    # 调用大模型
    if not st.session_state.word_info:
        if client:
            with st.spinner("AI 正在结合语境分析..."):
                sent = st.session_state.sentences[st.session_state.idx] if st.session_state.sentences else ""
                prompt = f"""你是语言专家。用户在句子 "{sent}" 中点击了 "{word}"。
请极简输出（禁止输出音标，禁止废话）：
1. 原形：
2. 文中释义：
3. 其他释义：
4. 常见变形：
5. 常用例句：（必须附带中文翻译，直接展示不要折叠）
6. 词根拆解：（若是医学词才写）"""
                text, err = ask_model(prompt, max_tokens=3000, temperature=0.1)
                st.session_state.word_info = text if text else f"查询失败，原因：{err}"
        else:
            st.session_state.word_info = "未配置 API_KEY。"
 
    st.info(st.session_state.word_info)
 
    # 收藏
    if st.button("⭐ 收藏入生词本", use_container_width=True):
        if word and not any(v['word'] == word for v in st.session_state.vocab):
            st.session_state.vocab.append({"word": word, "info": st.session_state.word_info})
            cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False))
            st.toast("已收藏！")
            st.rerun()
        else:
            st.toast("已在生词本中。")
