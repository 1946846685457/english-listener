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
 
# ================= 🌟 模型配置区（只改这一处即可） =================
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
/* 整句文本 */
.sent-box { font-size: 1.3rem; line-height: 1.9; padding: 4px 0 8px 0; word-break: break-word; }
/* 句中选中词：蓝色高亮 */
.sent-box .hl { background-color: #2563eb; color: #ffffff; border-radius: 4px; padding: 0 3px; }
/* 移除之前导致换行的 CSS，靠 columns 控制 */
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
 
default_states = {
    "view": "input", "sentences": [], "idx": 0,
    "audio_bytes": b"", "audio_ts": 0, "autoplay": False,
    "word_info": "", "current_word": "", "selected_word": "",
    "us_phonetic": "", "uk_phonetic": "", "phonetic_all": [],
    "word_audio": b"", "word_index": -1, "is_locked": False,
    "vocab": [], "raw_text": "", "current_lang": "英语 (English)",
    "model_chain": [], "model_pos": 0, "model_note": "", "degraded_note": "",
    "_cookie_read": False, "_restored": False, "_pending_save": False,
}
for k, v in default_states.items():
    if k not in st.session_state:
        st.session_state[k] = v
 
# ================= 模型可用性与自动降级 =================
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
    if not client:
        return None, "未配置 API_KEY。"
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
                    st.session_state["degraded_note"] = f"`{model}` 已不可用，已自动切到 `{chain[pos + 1]}`。"
                continue
            return None, last_err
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
 
# ================= 基础工具 =================
def make_audio(text, lang_code="en"):
    try:
        tts = gTTS(text=text, lang=lang_code)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except: return b""
 
def download_audio(url):
    if not url: return b""
    try:
        r = requests.get(url, timeout=6)
        if r.status_code == 200 and len(r.content) > 1000:
            return r.content
    except Exception:
        pass
    return b""
 
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+|\n+', (text or "").strip())
    return [p.strip() for p in parts if p.strip()]
 
def get_clean_phonetics(word):
    res = {"us_text": "", "uk_text": "", "audio": "", "all_texts": []}
    try:
        r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=4)
        if r.status_code != 200:
            return res
        data = r.json()
        if not isinstance(data, list) or not data:
            return res
        phonetics = data[0].get("phonetics", []) or []
        for p in phonetics:
            a = (p.get("audio") or "").lower()
            t = (p.get("text") or "").strip("/")
            if t and t not in res["all_texts"]:
                res["all_texts"].append(t)
            if "-us.mp3" in a and not res["us_text"]:
                res["us_text"], res["audio"] = t, res["audio"] or p.get("audio", "")
            elif "-uk.mp3" in a and not res["uk_text"]:
                res["uk_text"], res["audio"] = t, res["audio"] or p.get("audio", "")
        if not res["audio"] and phonetics:
            p0 = phonetics[0]
            res["audio"] = p0.get("audio", "")
            res["us_text"] = (p0.get("text") or "").strip("/")
    except Exception:
        pass
    return res
 
def word_audio(display_word, lang_code, dict_audio_url=""):
    if dict_audio_url:
        a = download_audio(dict_audio_url)
        if a: return a
    return make_audio(display_word, lang_code)
 
def context_phrase(sent, word_index, span=1): # 修改：将 span=3 改为 span=1
    toks = sent.split()
    lo = max(0, word_index - span)
    hi = min(len(toks), word_index + span + 1)
    return " ".join(toks[lo:hi])
 
def set_audio(audio):
    st.session_state.audio_bytes = audio
    st.session_state.audio_ts = int(time.time() * 1000)
    st.session_state.autoplay = True
 
def play_audio(audio):
    set_audio(audio)
    st.rerun()
 
def render_audio(autoplay=False):
    if not st.session_state.audio_bytes: return
    b64 = base64.b64encode(st.session_state.audio_bytes).decode("utf-8")
    auto = "autoplay" if autoplay else ""
    ts = st.session_state.get("audio_ts", 0)
    components.html(f'<audio {auto} controls style="width:100%;"><source src="data:audio/mp3;base64,{b64}#t={ts}"></audio>', height=60)
    st.session_state.autoplay = False
 
def sentence_html(sent, selected):
    if not selected:
        return f"<div class='sent-box'>{html.escape(sent)}</div>"
    out = []
    for tok in re.split(r"(\s+)", sent):
        if not tok: continue
        if tok.isspace():
            out.append(tok)
            continue
        clean = re.sub(r"[^\w'-]", "", tok).lower()
        if clean and clean == selected:
            out.append(f"<span class='hl'>{html.escape(tok)}</span>")
        else:
            out.append(html.escape(tok))
    return f"<div class='sent-box'>{''.join(out)}</div>"
 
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
 
st.session_state["model_chain"], st.session_state["model_note"] = build_chain()
 
# ================= 本地存档 =================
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
            st.session_state.vocab = d.get("vocab", []) or []
            st.session_state.idx = int(d.get("idx", 0) or 0)
            st.session_state.sentences = split_sentences(st.session_state.raw_text)
            if st.session_state.sentences:
                st.session_state.idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
                st.session_state.view = "reading"
            st.session_state["_restored"] = True
        except Exception:
            pass

# 强制立即写入 Cookie 的函数
def force_save_now():
    try:
        payload = json.dumps({
            "raw": st.session_state.raw_text[:1800],
            "idx": st.session_state.idx,
            "vocab": st.session_state.vocab[-50:],
        }, ensure_ascii=False)
        if len(payload) < 3800:
            cookie_manager.set("app_state", payload)
    except Exception:
        pass

def request_save():
    st.session_state["_pending_save"] = True
 
# ================= 侧边栏 =================
with st.sidebar:
    dn = st.session_state.pop("degraded_note", "")
    chain_len = len(st.session_state.get("model_chain") or [])
    st.caption(f"🧠 当前模型：`{current_model()}`（备选 {max(chain_len - 1, 0)} 个）")
    if dn:
        st.warning(dn)
    elif st.session_state.get("model_note"):
        st.warning(st.session_state["model_note"])
 
    with st.expander("☁️ 跨设备同步 (可选)"):
        if not st.session_state.get("sync_code"):
            if st.button("生成专属同步码", key="sb_sync_new"):
                st.session_state.sync_code = uuid.uuid4().hex[:8]
                st.rerun()
        if st.session_state.get("sync_code"):
            st.success(f"同步码：`{st.session_state.sync_code}`")
            col1, col2 = st.columns(2)
            if col1.button("⬆️ 上传", use_container_width=True, key="sb_up"):
                save_to_cloud(st.session_state.sync_code, {
                    "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                    "sentences": st.session_state.sentences, "idx": st.session_state.idx})
                st.success("已上传")
            if col2.button("⬇️ 下载", use_container_width=True, key="sb_dn"):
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
                st.caption(str(v.get('info', '')).replace("\n", " "))
                if st.button("🗑️ 删除", key=f"sb_del_{i}"):
                    st.session_state.vocab.remove(v)
                    request_save()
                    st.rerun()
 
# ================= 视图 1：输入页 =================
if st.session_state.view == "input":
    lang_option = st.selectbox("选择语言", ["英语 (English)", "日语 (日本語)", "法语 (Français)"], key="in_lang")
    st.session_state.current_lang = lang_option
    lang_code = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}[lang_option]
 
    raw_text = st.text_area("粘贴外语文本", height=200, value=st.session_state.raw_text)
    st.session_state.raw_text = raw_text
 
    if st.button("开始逐句精听", use_container_width=True, type="primary", key="in_start"):
        sents = split_sentences(raw_text)
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.view = "reading"
            st.session_state.selected_word = ""
            st.session_state.current_word = ""
            st.session_state.word_info = ""
            st.session_state.word_index = -1
            
            # 【修改点】解决首句杂音：只准备音频，但不设为自动播放
            st.session_state.audio_bytes = make_audio(sents[0], lang_code)
            st.session_state.audio_ts = int(time.time() * 1000)
            st.session_state.autoplay = False 
            
            request_save()
            force_save_now() # 【修改点】立即保存
            st.rerun()
 
# ================= 视图 2：阅读页 =================
elif st.session_state.view == "reading":
    lang_name = st.session_state.current_lang.split(" ")[0]
    lang_code = {"英语": "en", "日语": "ja", "法语": "fr"}[lang_name]
 
    col_back, col_lock = st.columns([1, 2])
    if col_back.button("⬅️ 重新导入", use_container_width=True, key="rd_back"):
        st.session_state.view = "input"
        st.session_state.selected_word = ""
        st.rerun()
    st.session_state.is_locked = col_lock.toggle("🔒 锁定文本", value=True, key="rd_lock")
 
    sent = st.session_state.sentences[st.session_state.idx]
    st.progress((st.session_state.idx + 1) / len(st.session_state.sentences))
    st.caption(f"第 {st.session_state.idx + 1} / {len(st.session_state.sentences)} 句")
 
    # 整句高亮显示
    st.markdown(sentence_html(sent, st.session_state.get("selected_word", "")), unsafe_allow_html=True)
 
    # ---- 【修改点】单词：固定 3 列，解决一整列问题。且给选中的按钮加 primary 变蓝 ----
    words = sent.split()
    cols = st.columns(3) 
    for i, w in enumerate(words):
        clean = re.sub(r"[^\w'-]", "", w).lower()
        is_selected = (clean == st.session_state.get("selected_word", ""))
        btn_type = "primary" if is_selected else "secondary"
        
        with cols[i % 3]:
            if st.button(w, key=f"wd_{st.session_state.idx}_{i}", use_container_width=True, type=btn_type):
                st.session_state.selected_word = clean
                st.session_state.current_word = clean
                st.session_state.word_index = i
                st.session_state.word_info = ""
                if lang_code == "en":
                    ph = get_clean_phonetics(clean)
                    st.session_state.us_phonetic = ph["us_text"]
                    st.session_state.uk_phonetic = ph["uk_text"]
                    st.session_state["phonetic_all"] = ph["all_texts"][:3]
                    audio = word_audio(w, lang_code, ph["audio"])
                else:
                    st.session_state.us_phonetic = ""
                    st.session_state.uk_phonetic = ""
                    st.session_state["phonetic_all"] = []
                    audio = word_audio(w, lang_code)
                st.session_state["word_audio"] = audio
                set_audio(audio)
                st.rerun()
 
    render_audio(autoplay=st.session_state.autoplay)
 
    # ---- 选中词操作区 ----
    if st.session_state.get("selected_word"):
        sel_word = st.session_state.selected_word
        wi = st.session_state.get("word_index", -1)
        us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
        uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
        all_ph = st.session_state.get("phonetic_all") or []
        ph_line = "  ".join([x for x in [f"美 {us_p}" if us_p else "", f"英 {uk_p}" if uk_p else ""] if x])
        st.markdown(
            f"**已选：{html.escape(sel_word)}**"
            + (f" <span style='color:#666;font-size:0.9rem;'>{ph_line}</span>" if ph_line else ""),
            unsafe_allow_html=True)
        if len(all_ph) > 1:
            st.caption("词典收录多个读音：" + " · ".join(f"/{t}/" for t in all_ph) + "（the、a 这类词会因语境不同）")
 
        ob1, ob2, ob3 = st.columns(3)
        if ob1.button("🔊 单词音", use_container_width=True, key=f"rd_w_{wi}"):
            play_audio(st.session_state.get("word_audio") or make_audio(sel_word, lang_code))
        if ob2.button("🔊 短语音", use_container_width=True, key=f"rd_c_{wi}"): # 【修改点】改名为短语音
            play_audio(make_audio(context_phrase(sent, wi), lang_code))
        if ob3.button("🔍 详情", use_container_width=True, type="primary", key=f"rd_d_{wi}"):
            st.session_state.view = "detail"
            st.rerun()
        st.caption("单词音是词典标准读法；短语音按原句前后各一个词合成。")
 
    st.divider()
 
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 重播整句", use_container_width=True, key="rd_sent_play"):
        play_audio(make_audio(sent, lang_code))
    if c2.button("⬅️ 上一句", disabled=(st.session_state.idx == 0), use_container_width=True,
                 key=f"rd_prev_{st.session_state.idx}"):
        st.session_state.idx -= 1
        st.session_state.selected_word = ""
        st.session_state.word_index = -1
        request_save()
        force_save_now() # 【修改点】立即保存本地
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code))
    if c3.button("下一句 ▶️", disabled=(st.session_state.idx >= len(st.session_state.sentences) - 1),
                 use_container_width=True, key=f"rd_next_{st.session_state.idx}"):
        st.session_state.idx += 1
        st.session_state.selected_word = ""
        st.session_state.word_index = -1
        request_save()
        force_save_now() # 【修改点】立即保存本地
        play_audio(make_audio(st.session_state.sentences[st.session_state.idx], lang_code))
 
    with st.expander("🗣️ 本句读法解析 (连读/弱读/翻译)"):
        if st.button("生成解析", key=f"rd_parse_{st.session_state.idx}"):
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
 
# ================= 视图 3：查词详情页 =================
elif st.session_state.view == "detail":
    st.button("⬅️ 返回阅读", key="dt_back",
              on_click=lambda: st.session_state.update(view="reading"))
 
    word = st.session_state.current_word
    us_p = f"/{st.session_state.us_phonetic}/" if st.session_state.us_phonetic else ""
    uk_p = f"/{st.session_state.uk_phonetic}/" if st.session_state.uk_phonetic else ""
    p_str = ""
    if us_p and uk_p: p_str = f"美 {us_p}  英 {uk_p}"
    elif us_p: p_str = f"美 {us_p}"
    elif uk_p: p_str = f"英 {uk_p}"
 
    st.markdown(f"## {word} <span style='font-size:18px; color:gray;'>{p_str}</span>", unsafe_allow_html=True)
    render_audio()
    st.divider()
 
    if not st.session_state.word_info:
        if client:
            with st.spinner("AI 正在结合语境分析..."):
                sent = st.session_state.sentences[st.session_state.idx] if st.session_state.sentences else ""
                # 【修改点】修改 Prompt，强制要求输出词性
                prompt = f"""你是语言专家。用户在句子 "{sent}" 中点击了 "{word}"。
请极简输出（禁止输出音标，禁止废话）：
1. 原形：
2. 文中释义：（必须标明词性，如 n., v., adj. 等）
3. 其他释义：（必须标明词性，如 n., v., adj. 等）
4. 常见变形：
5. 常用例句：（必须附带中文翻译，直接展示不要折叠）
6. 词根拆解：（若是医学词才写）"""
                text, err = ask_model(prompt, max_tokens=3000, temperature=0.1)
                st.session_state.word_info = text if text else f"查询失败，原因：{err}"
        else:
            st.session_state.word_info = "未配置 API_KEY。"
 
    st.info(st.session_state.word_info)
 
    if st.button("⭐ 收藏入生词本", use_container_width=True, key="dt_star"):
        if word and not any(v['word'] == word for v in st.session_state.vocab):
            st.session_state.vocab.append({"word": word, "info": st.session_state.word_info})
            request_save()
            force_save_now() # 【修改点】收藏后立即保存
            st.toast("已收藏！")
            st.rerun()
        else:
            st.toast("已在生词本中。")
 
# ================= 末尾统一写一次 cookie =================
if st.session_state.pop("_pending_save", False):
    force_save_now()
