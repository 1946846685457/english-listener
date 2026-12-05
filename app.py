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

# ================= 1. 页面配置与初始化 =================
st.set_page_config(page_title="智能外语阅读与精听", layout="wide")
st.title("🎧 智能外语精听")

@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url="https://api-inference.modelscope.cn/v1")
    except Exception as e:
        return None

client = get_client()

# 本地记忆
cookie_manager = stx.CookieManager()

# 状态初始化
for key in ["sentences", "idx", "audio_bytes", "autoplay", "word_info", 
            "current_word", "us_phonetic", "uk_phonetic", "is_locked", "vocab", "sync_code", "raw_text", "current_lang_name"]:
    if key not in st.session_state:
        if key == "sentences": st.session_state[key] = []
        elif key == "idx": st.session_state[key] = 0
        elif key in ["autoplay", "is_locked"]: st.session_state[key] = False
        elif key == "vocab": st.session_state[key] = [] 
        else: st.session_state[key] = ""

# 读取本地生词本
if not st.session_state.vocab and cookie_manager.get(cookie="my_vocab"):
    try:
        st.session_state.vocab = json.loads(cookie_manager.get(cookie="my_vocab"))
    except:
        pass

# ================= 2. 核心工具函数 =================
def make_audio(text, lang="en"):
    try:
        tts = gTTS(text=text, lang=lang)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except: return b""

def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    return [p.strip() for p in parts if p.strip()]

def get_phonetics(word):
    res_data = {"us_text": "", "uk_text": "", "audio": ""}
    try:
        res = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=3)
        if res.status_code == 200:
            phonetics = res.json()[0].get('phonetics', [])
            for p in phonetics:
                a, t = p.get('audio', ''), p.get('text', '')
                if '-us.mp3' in a: res_data["us_text"], res_data["audio"] = t, res_data["audio"] or a
                elif '-uk.mp3' in a: res_data["uk_text"], res_data["audio"] = t, res_data["audio"] or a
            if not res_data["audio"] and phonetics:
                res_data["audio"] = phonetics[0].get('audio', '')
                res_data["us_text"] = phonetics[0].get('text', '')
    except: pass
    return res_data

# 云端同步
def save_to_cloud(sync_code, data):
    if not sync_code: return
    blob_url = f"https://jsonblob.com/api/jsonBlob/{hashlib.md5(sync_code.encode()).hexdigest()[:10]}"
    try:
        res = requests.get(blob_url)
        if res.status_code == 200:
            requests.put(blob_url, json=data)
        else:
            requests.post("https://jsonblob.com/api/jsonBlob", json=data)
    except: pass

def load_from_cloud(sync_code):
    if not sync_code: return None
    blob_url = f"https://jsonblob.com/api/jsonBlob/{hashlib.md5(sync_code.encode()).hexdigest()[:10]}"
    try:
        res = requests.get(blob_url)
        if res.status_code == 200: return res.json()
    except: pass
    return None

def add_to_vocab(word, info):
    if word and not any(v['word'] == word for v in st.session_state.vocab):
        st.session_state.vocab.append({"word": word, "info": info})
        cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False), expires_at=None)
        if st.session_state.sync_code:
            save_to_cloud(st.session_state.sync_code, {
                "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                "sentences": st.session_state.sentences, "idx": st.session_state.idx
            })

# ================= 3. 侧边栏：生词本与云同步 =================
with st.sidebar:
    # 同步功能折叠，不跨设备不用管
    with st.expander("☁️ 跨设备同步 (可选)"):
        if not st.session_state.sync_code:
            if st.button("生成专属同步码"):
                st.session_state.sync_code = uuid.uuid4().hex[:8]
                st.rerun()
        if st.session_state.sync_code:
            st.success(f"同步码：`{st.session_state.sync_code}`")
            input_code = st.text_input("粘贴码回车", value=st.session_state.sync_code)
            if input_code != st.session_state.sync_code:
                st.session_state.sync_code = input_code
                st.rerun()
            col_sync1, col_sync2 = st.columns(2)
            with col_sync1:
                if st.button("⬆️ 上传", use_container_width=True):
                    save_to_cloud(st.session_state.sync_code, {
                        "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                        "sentences": st.session_state.sentences, "idx": st.session_state.idx
                    })
                    st.success("已上传！")
            with col_sync2:
                if st.button("⬇️ 下载", use_container_width=True):
                    cloud_data = load_from_cloud(st.session_state.sync_code)
                    if cloud_data and isinstance(cloud_data, dict):
                        st.session_state.vocab = cloud_data.get("vocab", [])
                        st.session_state.raw_text = cloud_data.get("raw_text", "")
                        st.session_state.sentences = cloud_data.get("sentences", [])
                        st.session_state.idx = cloud_data.get("idx", 0)
                        if st.session_state.sentences:
                            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx])
                        st.success("存档已恢复！")
                        st.rerun()
                    else:
                        st.error("云端暂无存档。")

    st.divider()
    st.header("📖 我的生词本")
    
    search_word = st.text_input("🔍 手动搜索单词")
    if search_word:
        st.session_state.current_word = search_word.lower()
        ph = get_phonetics(search_word.lower())
        st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
        if ph["audio"]:
            try: st.session_state.audio_bytes = requests.get(ph["audio"]).content
            except: pass
        else:
            st.session_state.audio_bytes = make_audio(search_word.lower())
            
        if client:
            with st.spinner("解析中..."):
                try:
                    prompt = f"请针对单词 '{search_word.lower()}' 给出极简解析（不写音标）：1. 原形 2. 释义 3. 变形 4. 词根(若是医学词)"
                    resp = client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": prompt}], temperature=0.1)
                    st.session_state.word_info = resp.choices[0].message.content
                except Exception as e:
                    st.session_state.word_info = f"API错误: {e}"
        else:
            st.session_state.word_info = "请配置 API_KEY"

    if not st.session_state.vocab:
        st.caption("暂无生词，阅读时点击单词右侧的 ⭐ 收藏。")
    else:
        for i, v in enumerate(reversed(st.session_state.vocab)):
            with st.expander(f"⭐ {v['word']}"):
                st.caption(v['info'].replace("\n", " "))
                if st.button("🗑️ 删除", key=f"del_{i}"):
                    st.session_state.vocab.remove(v)
                    cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False))
                    if st.session_state.sync_code:
                        save_to_cloud(st.session_state.sync_code, {
                            "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                            "sentences": st.session_state.sentences, "idx": st.session_state.idx
                        })
                    st.rerun()

# ================= 4. 主界面 =================
col_lang, col_lock = st.columns([2, 1])

with col_lang:
    # 导入文本后，隐藏下拉框，变成文字，防误触
    if st.session_state.sentences:
        st.info(f"当前语言：{st.session_state.get('current_lang_name', '英语 (English)')}")
        if st.button("🔄 切换语言", use_container_width=True):
            st.session_state.sentences = [] 
            st.session_state.current_lang_name = ""
            st.rerun()
        lang_option = st.session_state.current_lang_name
    else:
        lang_option = st.selectbox("选择语言", ["英语 (English)", "日语 (日本語)", "法语 (Français)"])
        st.session_state.current_lang_name = lang_option

    lang_code = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}[lang_option]
    lang_name = {"英语 (English)": "English", "日语 (日本語)": "Japanese", "法语 (Français)": "French"}[lang_option]

with col_lock:
    st.session_state.is_locked = st.toggle("🔒 锁定文本 (防误触)", value=st.session_state.is_locked)

raw_text = st.text_area("粘贴外语文本", height=120, disabled=st.session_state.is_locked, value=st.session_state.raw_text)
st.session_state.raw_text = raw_text 

if st.session_state.is_locked and raw_text:
    if st.button("🌐 一键全文翻译"):
        if client:
            with st.spinner("翻译中..."):
                try:
                    resp = client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": f"翻译成中文：\n{raw_text}"}])
                    st.success("翻译完成：")
                    st.write(resp.choices[0].message.content)
                except Exception as e: 
                    st.error(f"翻译失败，原因：{e}")

if not st.session_state.is_locked:
    if st.button("导入并开始逐句听", use_container_width=True):
        sents = split_sentences(raw_text)
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.audio_bytes = make_audio(sents[0], lang=lang_code) 
            st.session_state.autoplay = True
            st.session_state.word_info, st.session_state.current_word = "", ""
            st.rerun()

# 阅读区
if st.session_state.sentences:
    idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
    st.session_state.idx = idx
    sent = st.session_state.sentences[idx]

    st.progress((idx + 1) / len(st.session_state.sentences))
    st.caption(f"第 {idx + 1} / {len(st.session_state.sentences)} 句")

    # ---- 句子展示与单词按钮 (优化排版) ----
    words = sent.split() # 按空格切分，保留标点
    cols = st.columns(3) # 手机端一行 3 个最舒服
    
    for i, w in enumerate(words):
        clean_w = re.sub(r'[^\w\'-]', '', w).lower()
        with cols[i % 3]:
            if st.button(w, key=f"w_{idx}_{i}", use_container_width=True):
                st.session_state.current_word = clean_w
                st.session_state.word_info = "查询中..."
                
                if lang_code == "en":
                    ph = get_phonetics(clean_w)
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = ph["us_text"], ph["uk_text"]
                    if ph["audio"]:
                        try: st.session_state.audio_bytes = requests.get(ph["audio"]).content
                        except: st.session_state.audio_bytes = make_audio(w, lang=lang_code)
                    else: st.session_state.audio_bytes = make_audio(w, lang=lang_code)
                else:
                    st.session_state.us_phonetic, st.session_state.uk_phonetic = "", ""
                    st.session_state.audio_bytes = make_audio(w, lang=lang_code)
                st.session_state.autoplay = True
                
                if client:
                    with st.spinner("分析语境中..."):
                        try:
                            prompt = f"""你是精通{lang_name}的语言与医学专家。在句子 "{sent}" 中点击了 "{clean_w}"。
请极简解析（不要音标，不要废话）：
1. 原形：
2. 文中释义：(结合语境)
3. 其他释义：(简要)
4. 变形：(若有)
5. 词根拆解：(若是医学/学术术语才写)"""
                            if lang_code == "ja": prompt += "\n(日文请附上平假名注音)"
                            
                            resp = client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": prompt}], temperature=0.1)
                            st.session_state.word_info = resp.choices[0].message.content
                        except Exception as e:
                            st.session_state.word_info = f"API报错，原因：{e}"
                else:
                    st.session_state.word_info = "请配置 API_KEY。"
                st.rerun()

    # ---- 音频与单词解析区 ----
    st.divider()
    col_word, col_voice = st.columns([2, 1])
    
    with col_word:
        if st.session_state.current_word:
            us_ph = f"/{st.session_state.get('us_phonetic', '')}/" if st.session_state.get('us_phonetic') else ""
            uk_ph = f"/{st.session_state.get('uk_phonetic', '')}/" if st.session_state.get('uk_phonetic') else ""
            ph_str = f"美 [{us_ph}] 英 [{uk_ph}]"
            st.markdown(f"### {st.session_state.current_word} <span style='font-size:16px; color:gray;'>{ph_str}</span>", unsafe_allow_html=True)
            
            if st.session_state.word_info:
                st.info(st.session_state.word_info)
                if st.button("⭐ 收藏入生词本"):
                    add_to_vocab(st.session_state.current_word, st.session_state.word_info)
                    st.toast("已加入生词本！")

    with col_voice:
        if st.session_state.audio_bytes:
            audio_base64 = base64.b64encode(st.session_state.audio_bytes).decode('utf-8')
            autoplay_tag = "autoplay" if st.session_state.autoplay else ""
            ts = time.time() if st.session_state.autoplay else 0
            audio_html = f'<audio {autoplay_tag} controls style="width: 100%; margin-top:10px;"><source src="data:audio/mp3;base64,{audio_base64}#t={ts}"></audio>'
            components.html(audio_html, height=60)
            st.session_state.autoplay = False

    # ---- 句子发音解析 ----
    with st.expander("🗣️ 本句读法解析（连读/弱读/英文释义）"):
        st.caption("注意：TTS 是机器合成音。真实人类发音中的连读技巧需单独分析。")
        if st.button("🔍 生成解析"):
            if client:
                with st.spinner("正在分析发音现象..."):
                    try:
                        prompt = f"""你是资深语言教练。请分析句子："{sent}"
请极简给出：
1. 发音技巧：(连读、失去爆破、弱读等，标明具体位置)
2. 意群停顿：(在哪里断句)
3. 英文释义：(用简单的英文解释这句的意思)"""
                        resp = client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": prompt}])
                        st.success(resp.choices[0].message.content)
                    except Exception as e: 
                        st.error(f"解析失败，原因：{e}")

    # ---- 播放控制 ----
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔊 重播整句", use_container_width=True):
            st.session_state.autoplay = True
            st.rerun()
    with c2:
        if st.button("⬅️ 上一句", disabled=(idx == 0), use_container_width=True):
            st.session_state.idx = idx - 1
            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang=lang_code)
            st.session_state.autoplay = True
            st.session_state.current_word = "" 
            st.rerun()
    with c3:
        if st.button("下一句 ▶️", disabled=(idx >= len(st.session_state.sentences) - 1), use_container_width=True):
            st.session_state.idx = idx + 1
            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang=lang_code)
            st.session_state.autoplay = True
            st.session_state.current_word = "" 
            
            if st.session_state.sync_code:
                save_to_cloud(st.session_state.sync_code, {
                    "vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
                    "sentences": st.session_state.sentences, "idx": st.session_state.idx
                })
            st.rerun()

else:
    st.info("👉 在上方粘贴文本，点击“导入并开始逐句听”。")
