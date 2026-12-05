import streamlit as st
import re
import io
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
# 如果报错没模型，请把这里换成你目前可用的模型名称
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" 
# ==================================================================

# ================= 1. 页面配置与初始化 =================
st.set_page_config(page_title="智能外语阅读与精听", layout="centered")
st.title("🎧 智能外语精听")

@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url="https://api-inference.modelscope.cn/v1")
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
    "current_lang": "英语 (English)"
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
    st.session_state.sentences = json.loads(cookie_manager.get(cookie="my_sentences", "[]"))
    st.session_state.idx = int(cookie_manager.get(cookie="my_idx", 0))
    if st.session_state.sentences: st.session_state.view = "reading"

# ================= 2. 核心工具函数 =================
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
    """获取干净的英美音标和音频，处理斜杠问题"""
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

# ================= 3. 侧边栏 =================
with st.sidebar:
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

# ================= 4. 视图 1：输入页 =================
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
            st.session_state.audio_bytes = make_audio(sents[0], lang_code)
            st.session_state.autoplay = True
            st.session_state.selected_word = ""
            # 保存本地缓存
            cookie_manager.set("my_raw_text", raw_text)
            cookie_manager.set("my_sentences", json.dumps(sents))
            cookie_manager.set("my_idx", "0")
            st.rerun()

# ================= 5. 视图 2：阅读页 =================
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
    
    # 拆词排版（强制 3 列，点击高亮并发音）
    words = sent.split()
    cols = st.columns(3)
    for i, w in enumerate(words):
        clean_w = re.sub(r'[^\w\'-]', '', w).lower()
        with cols[i % 3]:
            # 高亮判断
            is_selected = (clean_w == st.session_state.get("selected_word", ""))
            btn_type = "primary" if is_selected else "secondary"
            
            if st.button(w, key=f"btn_{st.session_state.idx}_{i}", use_container_width=True, type=btn_type):
                st.session_state.current_word = clean_w
                st.session_state.selected_word = clean_w 
                st.session_state.word_info = "" # 清空上次的查词信息
                
                if lang_code == "en":
                    ph = get_clean_phonetics(clean_w)
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                    if ph["audio"]:
                        try: st.session_state.audio_bytes = requests.get(ph["audio"]).content
                        except: st.session_state.audio_bytes = make_audio(w, lang_code)
                    else:
                        st.session_state.audio_bytes = make_audio(w, lang_code)
                else:
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = "", ""
                    st.session_state.audio_bytes = make_audio(w, lang_code)
                
                st.session_state.autoplay = True
                st.rerun()

    # ---- 跳转详情页的选择按钮 ----
    if st.session_state.get("selected_word"):
        if st.button(f"🔍 查看 [{st.session_state.selected_word}] 的详细解析", use_container_width=True, type="primary"):
            st.session_state.view = "detail"
            st.rerun()

    st.divider()
    
    # 播放器
    if st.session_state.audio_bytes:
        audio_b64 = base64.b64encode(st.session_state.audio_bytes).decode('utf-8')
        auto_tag = "autoplay" if st.session_state.autoplay else ""
        components.html(f'<audio {auto_tag} controls style="width:100%;"><source src="data:audio/mp3;base64,{audio_b64}"></audio>', height=60)
        st.session_state.autoplay = False

    # 底部控制
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 重播整句", use_container_width=True):
        st.session_state.audio_bytes = make_audio(sent, lang_code)
        st.session_state.autoplay = True
        st.rerun()
    if c2.button("⬅️ 上一句", disabled=(st.session_state.idx == 0), use_container_width=True):
        st.session_state.idx -= 1
        st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang_code)
        st.session_state.autoplay = True
        st.session_state.selected_word = "" 
        cookie_manager.set("my_idx", str(st.session_state.idx))
        st.rerun()
    if c3.button("下一句 ▶️", disabled=(st.session_state.idx >= len(st.session_state.sentences) - 1), use_container_width=True):
        st.session_state.idx += 1
        st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang_code)
        st.session_state.autoplay = True
        st.session_state.selected_word = ""
        cookie_manager.set("my_idx", str(st.session_state.idx))
        st.rerun()

    # 整句解析
    with st.expander("🗣️ 本句读法解析 (连读/弱读/翻译)"):
        if st.button("生成解析"):
            if client:
                with st.spinner("分析中..."):
                    try:
                        prompt = f"请分析英文句子：'{sent}'。请直接输出：\n1. 发音技巧（连读、弱读等）\n2. 意群停顿\n3. 中文翻译\n要求极简，直接给结果，不要废话。"
                        resp = client.chat.completions.create(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}])
                        st.markdown(resp.choices[0].message.content)
                    except Exception as e: st.error(f"失败: {e}")

# ================= 6. 视图 3：查词详情页 =================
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
    
    if st.session_state.audio_bytes:
        audio_b64 = base64.b64encode(st.session_state.audio_bytes).decode('utf-8')
        components.html(f'<audio controls style="width:100%;"><source src="data:audio/mp3;base64,{audio_b64}"></audio>', height=60)

    st.divider()
    
    # 调用大模型
    if not st.session_state.word_info:
        if client:
            with st.spinner("AI 正在结合语境分析..."):
                try:
                    sent = st.session_state.sentences[st.session_state.idx]
                    prompt = f"""你是语言专家。用户在句子 "{sent}" 中点击了 "{word}"。
请极简输出（禁止输出音标，禁止废话）：
1. 原形：
2. 文中释义：
3. 其他释义：
4. 常见变形：
5. 常用例句：（必须附带中文翻译，直接展示不要折叠）
6. 词根拆解：（若是医学词才写）"""
                    resp = client.chat.completions.create(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}], temperature=0.1)
                    st.session_state.word_info = resp.choices[0].message.content
                except Exception as e:
                    st.session_state.word_info = f"查询失败，原因：{e}"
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
