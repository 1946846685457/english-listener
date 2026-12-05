import streamlit as st
import re
import io
import json
import requests
import uuid
from gtts import gTTS
from openai import OpenAI
import extra_streamlit_components as stx

# ================= 模型配置 =================
MODEL_NAME = "Qwen/Qwen3.8-27B"
MODEL_FALLBACKS = [
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.5-397B-A17B",
    "Qwen/Qwen3.8-Flash-Next",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "ZhipuAI/GLM-4.7-Flash",
]
BASE_URL = "https://api-inference.modelscope.cn/v1"
LANGUAGES = {
    "英语 (English)": {"code": "en", "name": "English", "analysis": "连读、弱读、失去爆破、意群停顿"},
    "日语 (日本語)": {"code": "ja", "name": "Japanese", "analysis": "促音、长音、拗音、音调、拍数与停顿"},
    "法语 (Français)": {"code": "fr", "name": "French", "analysis": "联诵、省音、连音、音节与停顿"},
}
HISTORY_LIMIT = 20

st.set_page_config(page_title="智能外语阅读与精听", layout="wide")
st.title("🎧 智能外语精听")
cookie_manager = stx.CookieManager()

@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url=BASE_URL, timeout=90, max_retries=1)
    except Exception:
        return None

client = get_client()

# 读取浏览器本地 Cookie，首次加载时用于恢复语言、锁定状态和搜索历史。
def read_cookie_json(name, default):
    value = cookie_manager.get(cookie=name)
    if not value:
        return default
    try:
        decoded = json.loads(value)
        return decoded if isinstance(decoded, type(default)) else default
    except (TypeError, ValueError):
        return default

saved_language = cookie_manager.get(cookie="selected_language")
saved_lock = cookie_manager.get(cookie="lock_language")
saved_history = read_cookie_json("search_history", [])
saved_vocab = read_cookie_json("my_vocab", [])

DEFAULTS = {
    "sentences": [], "idx": 0, "audio_bytes": b"", "word_audio_us": b"", "word_audio_uk": b"",
    "word_example_audios": [], "autoplay": False, "word_info": "", "word_examples": [],
    "current_word": "", "us_phonetic": "", "uk_phonetic": "", "is_locked": False,
    "lock_language": str(saved_lock).lower() == "true", "vocab": saved_vocab, "sync_code": "",
    "raw_text": "", "word_source": "", "page": "main", "search_history": saved_history[:HISTORY_LIMIT],
    "current_lang_name": saved_language if saved_language in LANGUAGES else "英语 (English)",
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
if "language_select" not in st.session_state:
    st.session_state.language_select = st.session_state.current_lang_name
if "search_input" not in st.session_state:
    st.session_state.search_input = ""


def make_audio(text, lang="en", tld=None):
    try:
        options = {"text": text, "lang": lang}
        if tld:
            options["tld"] = tld
        output = io.BytesIO()
        gTTS(**options).write_to_fp(output)
        return output.getvalue()
    except Exception:
        return b""


def split_sentences(text):
    parts = re.split(r'(?<=[.!?。！？])\s*|\n+', text.strip())
    return [part.strip() for part in parts if part.strip()]


def get_phonetics(word):
    result = {"us_text": "", "uk_text": "", "us_audio": "", "uk_audio": "", "fallback_audio": ""}
    try:
        response = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=5)
        if response.status_code == 200:
            for entry in response.json():
                for item in entry.get("phonetics", []):
                    url, text = item.get("audio", "") or "", item.get("text", "") or ""
                    lowered = url.lower()
                    if "-us." in lowered:
                        result["us_audio"] = result["us_audio"] or url
                        result["us_text"] = result["us_text"] or text
                    elif "-uk." in lowered:
                        result["uk_audio"] = result["uk_audio"] or url
                        result["uk_text"] = result["uk_text"] or text
                    elif url:
                        result["fallback_audio"] = result["fallback_audio"] or url
                    if text and not result["us_text"] and not result["uk_text"]:
                        result["us_text"] = text
    except (requests.RequestException, ValueError, TypeError):
        pass
    return result


def download_audio(url):
    if not url:
        return b""
    try:
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        return response.content
    except requests.RequestException:
        return b""


def set_word_pronunciations(word, lang_code):
    st.session_state.word_audio_us = b""
    st.session_state.word_audio_uk = b""
    st.session_state.us_phonetic = ""
    st.session_state.uk_phonetic = ""
    if lang_code == "en":
        phonetics = get_phonetics(word)
        st.session_state.us_phonetic = phonetics["us_text"]
        st.session_state.uk_phonetic = phonetics["uk_text"]
        st.session_state.word_audio_us = download_audio(phonetics["us_audio"] or phonetics["fallback_audio"])
        st.session_state.word_audio_uk = download_audio(phonetics["uk_audio"] or phonetics["fallback_audio"])
        if not st.session_state.word_audio_us:
            st.session_state.word_audio_us = make_audio(word, "en", tld="com")
        if not st.session_state.word_audio_uk:
            st.session_state.word_audio_uk = make_audio(word, "en", tld="co.uk")
    elif lang_code == "ja":
        st.session_state.word_audio_us = make_audio(word, "ja")
    else:
        st.session_state.word_audio_us = make_audio(word, "fr")


def resolve_model():
    try:
        response = requests.get(f"{BASE_URL}/models", timeout=10)
        response.raise_for_status()
        available = [item.get("id") for item in response.json().get("data", [])]
        if MODEL_NAME in available:
            return MODEL_NAME
        for candidate in MODEL_FALLBACKS:
            if candidate in available:
                return candidate
    except Exception:
        pass
    return MODEL_NAME


@st.cache_data(ttl=1800, show_spinner=False)
def cached_model():
    return resolve_model()

st.session_state.active_model = cached_model()


def chat(prompt, temperature=0.1, max_tokens=3000):
    if not client:
        return None, "未配置 API_KEY，请在 .streamlit/secrets.toml 里填写。"
    payload = {"model": st.session_state.active_model, "messages": [{"role": "user", "content": prompt}],
               "temperature": temperature, "max_tokens": max_tokens}
    try:
        try:
            response = client.chat.completions.create(**payload, extra_body={"reasoning_effort": "low"})
        except Exception as error:
            if any(token in str(error).lower() for token in ("reasoning", "extra", "unknown field", "invalid_request", "400")):
                response = client.chat.completions.create(**payload)
            else:
                raise
        text = (response.choices[0].message.content or "").strip()
        return (text, None) if text else (None, "模型返回了空内容")
    except Exception as error:
        return None, str(error)


def parse_word_details(raw_text):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("details must be an object")
        fields = []
        for key, label in (("definition", "释义"), ("forms", "常见变形"), ("pronunciation", "发音提示"), ("medical_root", "词根")):
            if data.get(key):
                fields.append(f"{label}：{data[key]}")
        examples = data.get("examples", [])
        if not isinstance(examples, list):
            examples = []
        examples = [item for item in examples if isinstance(item, dict) and item.get("text")]
        return "\n\n".join(fields) or "暂无释义。", examples[:3]
    except (ValueError, TypeError, json.JSONDecodeError):
        return raw_text, []


def lookup_word_details(word, lang_option, context=None):
    config = LANGUAGES[lang_option]
    language = config["name"]
    context_prompt = f'结合句子“{context}”解释该词在文中的含义。' if context else ""
    if config["code"] == "ja":
        phonetic_instruction = "发音提示可写平假名、促音、长音、拗音和音调；不要给英语音标。"
    elif config["code"] == "fr":
        phonetic_instruction = "发音提示使用法语国际音标，并可说明联诵、省音；不要给英语音标。"
    else:
        phonetic_instruction = "发音提示分别提供美式和英式 IPA 音标。"
    prompt = f'''请解析单词 {word!r}（语言：{language}）。{context_prompt}
只返回合法 JSON，不要 Markdown，结构为：
{{"definition":"简洁中文释义","forms":"常见变形，没有则留空","pronunciation":"{phonetic_instruction}","medical_root":"仅医学/学术术语填写，否则留空","examples":[{{"text":"所选语言的自然常用例句","translation":"中文翻译"}},{{"text":"所选语言的另一条例句","translation":"中文翻译"}}]}}
例句必须使用所选语言。普通词不要特意说明词根。'''
    with st.spinner("解析单词和例句中..."):
        text, error = chat(prompt, temperature=0.1, max_tokens=1400)
    if not text:
        st.session_state.word_info = f"解析失败：{error}"
        st.session_state.word_examples = []
        st.session_state.word_example_audios = []
        return
    st.session_state.word_info, st.session_state.word_examples = parse_word_details(text)
    lang_code = config["code"]
    tld = "co.uk" if lang_code == "en" else None
    st.session_state.word_example_audios = [make_audio(item["text"], lang_code, tld=tld) for item in st.session_state.word_examples]


def progress_payload():
    return {"vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
            "sentences": st.session_state.sentences, "idx": st.session_state.idx,
            "current_lang_name": st.session_state.current_lang_name}


def save_to_cloud(sync_code, data):
    try:
        response = requests.put(f"https://jsonblob.com/api/jsonBlob/{sync_code}", json=data, timeout=15)
        response.raise_for_status()
        return True, ""
    except requests.RequestException as error:
        return False, str(error)


def load_from_cloud(sync_code):
    try:
        response = requests.get(f"https://jsonblob.com/api/jsonBlob/{sync_code}", timeout=15)
        return response.json() if response.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def create_cloud_blob(data):
    response = requests.post("https://jsonblob.com/api/jsonBlob", json=data, timeout=15)
    response.raise_for_status()
    match = re.search(r"/api/jsonBlob/([^/?#]+)", response.headers.get("Location", ""))
    if match:
        return match.group(1)
    try:
        result = response.json()
        if result.get("id") or result.get("blobId"):
            return str(result.get("id") or result.get("blobId"))
    except (ValueError, AttributeError):
        pass
    raise RuntimeError("云端没有返回存档 ID")


def auto_save_progress():
    if st.session_state.sync_code:
        ok, error = save_to_cloud(st.session_state.sync_code, progress_payload())
        if not ok:
            st.warning(f"进度自动保存失败：{error}")


def add_to_vocab(word, info):
    if word and not any(item.get("word") == word for item in st.session_state.vocab):
        st.session_state.vocab.append({"word": word, "info": info})
        cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False), expires_at=None)
        auto_save_progress()


def add_search_history(word):
    history = [word] + [item for item in st.session_state.search_history if item != word]
    st.session_state.search_history = history[:HISTORY_LIMIT]
    cookie_manager.set("search_history", json.dumps(st.session_state.search_history, ensure_ascii=False), expires_at=None)


def choose_history_word():
    selected = st.session_state.get("history_select", "")
    if selected and selected != "选择历史搜索…":
        st.session_state.search_input = selected


def on_language_change():
    selected = st.session_state.language_select
    if selected in LANGUAGES:
        st.session_state.current_lang_name = selected
        cookie_manager.set("selected_language", selected, expires_at=None)
        if st.session_state.get("current_word"):
            st.session_state.page = "main"
            st.session_state.current_word = ""
            st.session_state.word_info = ""
            st.session_state.word_examples = []


def show_word_details(prefix):
    language = st.session_state.current_lang_name
    code = LANGUAGES[language]["code"]
    st.subheader(st.session_state.current_word)
    if code == "en":
        if st.session_state.us_phonetic:
            st.caption(f"美式音标：/{st.session_state.us_phonetic}/")
        if st.session_state.word_audio_us:
            st.audio(st.session_state.word_audio_us, format="audio/mp3")
            st.caption("🔊 美式发音")
        if st.session_state.uk_phonetic:
            st.caption(f"英式音标：/{st.session_state.uk_phonetic}/")
        if st.session_state.word_audio_uk:
            st.audio(st.session_state.word_audio_uk, format="audio/mp3")
            st.caption("🔊 英式发音")
    elif code == "ja":
        if st.session_state.us_phonetic:
            st.caption(f"假名/音调：{st.session_state.us_phonetic}")
        if st.session_state.word_audio_us:
            st.audio(st.session_state.word_audio_us, format="audio/mp3")
            st.caption("🔊 日语发音")
    else:
        if st.session_state.us_phonetic:
            st.caption(f"法语音标：/{st.session_state.us_phonetic}/")
        if st.session_state.word_audio_us:
            st.audio(st.session_state.word_audio_us, format="audio/mp3")
            st.caption("🔊 法语发音")
    if st.session_state.word_info:
        st.info(st.session_state.word_info)
    if st.session_state.word_examples:
        st.markdown("**常用例句**")
        for index, example in enumerate(st.session_state.word_examples):
            st.markdown(f"{index + 1}. {example['text']}\n\n　{example.get('translation', '')}")
            audio = st.session_state.word_example_audios[index] if index < len(st.session_state.word_example_audios) else b""
            if audio:
                st.audio(audio, format="audio/mp3")
    if st.session_state.word_info and st.button("⭐ 收藏入生词本", key=f"save_{prefix}"):
        add_to_vocab(st.session_state.current_word, st.session_state.word_info)
        st.toast("已加入生词本！")


# 侧边栏保留生词本和云同步，不展示模型名称或 ID。
with st.sidebar:
    with st.expander("☁️ 跨设备同步 (可选)"):
        if not st.session_state.sync_code:
            if st.button("生成专属同步码"):
                try:
                    st.session_state.sync_code = create_cloud_blob(progress_payload())
                    st.success("同步码已生成，请保存以便跨设备恢复。")
                    st.rerun()
                except Exception as error:
                    st.error(f"创建云端存档失败：{error}")
        if st.session_state.sync_code:
            st.success(f"同步码：`{st.session_state.sync_code}`")
            code_input = st.text_input("粘贴码回车", value=st.session_state.sync_code, key="sync_code_input")
            if code_input != st.session_state.sync_code:
                st.session_state.sync_code = code_input.strip()
                st.rerun()
            left, right = st.columns(2)
            with left:
                if st.button("⬆️ 上传", use_container_width=True):
                    ok, error = save_to_cloud(st.session_state.sync_code, progress_payload())
                    st.success("已上传！") if ok else st.error(f"上传失败：{error}")
            with right:
                if st.button("⬇️ 下载", use_container_width=True):
                    cloud = load_from_cloud(st.session_state.sync_code)
                    if isinstance(cloud, dict):
                        st.session_state.vocab = cloud.get("vocab", [])
                        st.session_state.raw_text = cloud.get("raw_text", "")
                        st.session_state.sentences = cloud.get("sentences", [])
                        language = cloud.get("current_lang_name", "英语 (English)")
                        st.session_state.current_lang_name = language if language in LANGUAGES else "英语 (English)"
                        st.session_state.language_select = st.session_state.current_lang_name
                        st.session_state.idx = max(0, min(int(cloud.get("idx", 0)), max(0, len(st.session_state.sentences) - 1)))
                        if st.session_state.sentences:
                            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], LANGUAGES[st.session_state.current_lang_name]["code"])
                        st.success("存档已恢复！")
                        st.rerun()
                    else:
                        st.error("云端暂无存档，或同步码无效。")
    st.divider()
    st.header("📖 我的生词本")
    if not st.session_state.vocab:
        st.caption("暂无生词，阅读时可收藏单词。")
    else:
        for index, item in enumerate(reversed(st.session_state.vocab)):
            with st.expander(f"⭐ {item.get('word', '')}"):
                st.caption(item.get("info", "").replace("\n", " "))
                if st.button("🗑️ 删除", key=f"delete_vocab_{index}"):
                    st.session_state.vocab.remove(item)
                    cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False), expires_at=None)
                    auto_save_progress()
                    st.rerun()

# 先选语言并锁定，再进入搜索或文本阅读流程。
st.selectbox("选择语言", list(LANGUAGES.keys()), key="language_select", disabled=st.session_state.lock_language, on_change=on_language_change)
st.session_state.current_lang_name = st.session_state.language_select
lock_col, text_lock_col = st.columns(2)
with lock_col:
    new_lock = st.toggle("🔒 锁定语言", value=st.session_state.lock_language, key="lock_language_toggle")
    if new_lock != st.session_state.lock_language:
        st.session_state.lock_language = new_lock
        cookie_manager.set("lock_language", str(new_lock).lower(), expires_at=None)
with text_lock_col:
    st.session_state.is_locked = st.toggle("🔒 锁定文本 (防误触)", value=st.session_state.is_locked, key="text_lock_toggle")

if st.session_state.page == "detail":
    if st.button("← 返回主页面"):
        st.session_state.page = "main"
        st.rerun()
    show_word_details("detail")
else:
    st.subheader("单词搜索")
    history = st.session_state.search_history
    if history:
        st.selectbox("搜索历史（选择后回填）", ["选择历史搜索…"] + history, key="history_select", on_change=choose_history_word)
    with st.form("main_word_search", clear_on_submit=False):
        search_col, button_col = st.columns([8, 1])
        with search_col:
            search_word = st.text_input("输入单词", key="search_input", label_visibility="collapsed", placeholder="输入单词…")
        with button_col:
            search_submitted = st.form_submit_button("🔍", help="搜索单词", use_container_width=True)
    if search_submitted:
        word = re.sub(r"[^\w'-]", "", search_word.strip()).lower()
        if word:
            add_search_history(word)
            st.session_state.current_word = word
            st.session_state.word_source = "search"
            st.session_state.word_info = ""
            st.session_state.word_examples = []
            set_word_pronunciations(word, LANGUAGES[st.session_state.current_lang_name]["code"])
            lookup_word_details(word, st.session_state.current_lang_name)
            st.session_state.page = "detail"
            st.rerun()

    raw_text = st.text_area("粘贴外语文本", height=120, disabled=st.session_state.is_locked, value=st.session_state.raw_text, key="text_input")
    st.session_state.raw_text = raw_text
    lang_option = st.session_state.current_lang_name
    lang_config = LANGUAGES[lang_option]
    lang_code = lang_config["code"]
    if st.session_state.is_locked and raw_text and st.button("🌐 一键全文翻译"):
        text, error = chat(f"将以下{lang_config['name']}文本翻译成中文：\n{raw_text}", max_tokens=4000)
        st.success(text) if text else st.error(f"翻译失败：{error}")
    if not st.session_state.is_locked and st.button("导入并开始逐句听", use_container_width=True):
        sentences = split_sentences(raw_text)
        if sentences:
            st.session_state.sentences = sentences
            st.session_state.idx = 0
            st.session_state.audio_bytes = make_audio(sentences[0], lang_code)
            st.session_state.autoplay = True
            st.session_state.current_word = ""
            st.session_state.word_info = ""
            auto_save_progress()
            st.rerun()

    if st.session_state.sentences:
        idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
        st.session_state.idx = idx
        sentence = st.session_state.sentences[idx]
        st.progress((idx + 1) / len(st.session_state.sentences))
        st.caption(f"第 {idx + 1} / {len(st.session_state.sentences)} 句")
        for index, token in enumerate(sentence.split()):
            word = re.sub(r"[^\w'-]", "", token).lower()
            if word and st.button(token, key=f"sentence_word_{idx}_{index}"):
                st.session_state.current_word = word
                st.session_state.word_source = "reader"
                st.session_state.word_info = ""
                st.session_state.word_examples = []
                set_word_pronunciations(word, lang_code)
                lookup_word_details(word, lang_option, context=sentence)
                st.session_state.page = "detail"
                st.rerun()
        if st.session_state.audio_bytes:
            # st.audio 使用浏览器原生音频元数据计算时长，避免自定义 data URL 显示 0 秒。
            st.audio(st.session_state.audio_bytes, format="audio/mp3", autoplay=st.session_state.autoplay)
            st.session_state.autoplay = False
        with st.expander("🗣️ 本句发音与停顿解析"):
            st.caption(f"分析内容：{lang_config['analysis']}")
            if st.button("🔍 生成解析"):
                if lang_code == "ja":
                    prompt = f"分析日语句子：{sentence}\n说明促音、长音、拗音、音调、拍数、停顿和中文释义。"
                elif lang_code == "fr":
                    prompt = f"分析法语句子：{sentence}\n说明联诵、省音、连音、音节、停顿和中文释义。"
                else:
                    prompt = f"分析英语句子：{sentence}\n说明连读、弱读、失去爆破、意群停顿和简单英文释义。"
                result, error = chat(prompt)
                st.success(result) if result else st.error(f"解析失败：{error}")
        prev_col, replay_col, next_col = st.columns(3)
        with prev_col:
            if st.button("⬅️ 上一句", disabled=idx == 0, use_container_width=True):
                st.session_state.idx -= 1
                st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang_code)
                auto_save_progress()
                st.rerun()
        with replay_col:
            if st.button("🔊 重播整句", use_container_width=True):
                st.session_state.autoplay = True
                st.rerun()
        with next_col:
            if st.button("下一句 ▶️", disabled=idx >= len(st.session_state.sentences) - 1, use_container_width=True):
                st.session_state.idx += 1
                st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang_code)
                auto_save_progress()
                st.rerun()
    else:
        st.info("👉 选择语言后，可搜索单词或粘贴文本开始逐句听。")
