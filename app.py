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

# ================= 0. 模型配置区 =================
# 自动巡检脚本只会修改下面这一行的值，请勿改动格式（保留 "MODEL_NAME = " 前缀和双引号）
MODEL_NAME = "Qwen/Qwen3.8-27B"

# 当 MODEL_NAME 不在免费清单时，按顺序找第一个可用的顶上
MODEL_FALLBACKS = [
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.5-397B-A17B",
    "Qwen/Qwen3.8-Flash-Next",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "ZhipuAI/GLM-4.7-Flash",
]
BASE_URL = "https://api-inference.modelscope.cn/v1"

# ================= 1. 页面配置与初始化 =================
st.set_page_config(page_title="智能外语阅读与精听", layout="wide")
st.title("🎧 智能外语精听")


@st.cache_resource
def get_client():
    try:
        return OpenAI(api_key=st.secrets["API_KEY"], base_url=BASE_URL, timeout=90, max_retries=1)
    except Exception:
        return None


client = get_client()
cookie_manager = stx.CookieManager()

# 状态初始化
for key in ["sentences", "idx", "audio_bytes", "word_audio_us", "word_audio_uk", "word_example_audios",
            "autoplay", "word_info", "word_examples", "current_word", "us_phonetic", "uk_phonetic",
            "is_locked", "vocab", "sync_code", "raw_text", "current_lang_name", "word_source"]:
    if key not in st.session_state:
        if key == "sentences": st.session_state[key] = []
        elif key == "idx": st.session_state[key] = 0
        elif key in ["autoplay", "is_locked"]: st.session_state[key] = False
        elif key in ["vocab", "word_examples", "word_example_audios"]: st.session_state[key] = []
        elif key in ["audio_bytes", "word_audio_us", "word_audio_uk"]: st.session_state[key] = b""
        else: st.session_state[key] = ""

# 读取本地生词本
if not st.session_state.vocab and cookie_manager.get(cookie="my_vocab"):
    try:
        st.session_state.vocab = json.loads(cookie_manager.get(cookie="my_vocab"))
    except Exception:
        pass


# ================= 2. 核心工具函数 =================
def make_audio(text, lang="en", tld=None):
    try:
        options = {"text": text, "lang": lang}
        if tld:
            options["tld"] = tld
        tts = gTTS(**options)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return b""


def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def download_audio(url):
    if not url:
        return b""
    try:
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        return response.content
    except requests.RequestException:
        return b""


def get_phonetics(word):
    """分别获取美音、英音音标和发音；接口缺少某一项时由 TTS 兜底。"""
    result = {"us_text": "", "uk_text": "", "us_audio": "", "uk_audio": "", "fallback_audio": ""}
    try:
        response = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=5)
        if response.status_code == 200:
            entries = response.json()
            for entry in entries:
                for phonetic in entry.get("phonetics", []):
                    audio_url = phonetic.get("audio", "") or ""
                    text = phonetic.get("text", "") or ""
                    normalized_url = audio_url.lower()
                    if "-us." in normalized_url or "-us.mp3" in normalized_url:
                        result["us_audio"] = result["us_audio"] or audio_url
                        result["us_text"] = result["us_text"] or text
                    elif "-uk." in normalized_url or "-uk.mp3" in normalized_url:
                        result["uk_audio"] = result["uk_audio"] or audio_url
                        result["uk_text"] = result["uk_text"] or text
                    elif audio_url:
                        result["fallback_audio"] = result["fallback_audio"] or audio_url
                    if text and not result["us_text"] and not result["uk_text"]:
                        result["us_text"] = text
    except (requests.RequestException, ValueError, TypeError, KeyError):
        pass
    return result


def set_word_pronunciations(word, lang_code="en"):
    """缓存当前单词的美音、英音音频。"""
    st.session_state.word_audio_us = b""
    st.session_state.word_audio_uk = b""
    st.session_state.us_phonetic = ""
    st.session_state.uk_phonetic = ""
    if lang_code == "en":
        phonetics = get_phonetics(word)
        st.session_state.us_phonetic = phonetics["us_text"]
        st.session_state.uk_phonetic = phonetics["uk_text"]
        st.session_state.word_audio_us = download_audio(phonetics["us_audio"])
        st.session_state.word_audio_uk = download_audio(phonetics["uk_audio"])
        if not st.session_state.word_audio_us and phonetics["fallback_audio"]:
            st.session_state.word_audio_us = download_audio(phonetics["fallback_audio"])
        if not st.session_state.word_audio_uk and phonetics["fallback_audio"]:
            st.session_state.word_audio_uk = download_audio(phonetics["fallback_audio"])
        if not st.session_state.word_audio_us:
            st.session_state.word_audio_us = make_audio(word, "en", tld="com")
        if not st.session_state.word_audio_uk:
            st.session_state.word_audio_uk = make_audio(word, "en", tld="co.uk")
    else:
        st.session_state.word_audio_us = make_audio(word, lang_code)
        st.session_state.word_audio_uk = st.session_state.word_audio_us


def parse_word_details(raw_text):
    """解析模型返回的 JSON 详情，并兼容模型未按 JSON 格式输出的情况。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("details must be an object")
        details = []
        if data.get("definition"):
            details.append(f"释义：{data['definition']}")
        if data.get("forms"):
            details.append(f"常见变形：{data['forms']}")
        # 仅在确实是医学/学术术语且模型提供词根时显示，不对普通词特别说明。
        if data.get("medical_root"):
            details.append(f"词根：{data['medical_root']}")
        examples = data.get("examples", [])
        if not isinstance(examples, list):
            examples = []
        examples = [item for item in examples if isinstance(item, dict) and item.get("en")]
        return "\n\n".join(details) or "暂无释义。", examples[:3]
    except (ValueError, TypeError, json.JSONDecodeError):
        return raw_text, []


def lookup_word_details(word, lang_name="English", context=None):
    if not client:
        st.session_state.word_info = "请配置 API_KEY"
        st.session_state.word_examples = []
        st.session_state.word_example_audios = []
        return
    context_text = f'结合句子“{context}”解释单词在文中的意思。' if context else ""
    prompt = f"""请为外语学习者解析单词 {word!r}（语言：{lang_name}）。{context_text}
仅返回合法 JSON，不要使用 Markdown 代码块，字段如下：
{{"definition":"简洁中文释义","forms":"常见词形变化；没有则留空","medical_root":"仅当该词确实是医学/学术术语时写词根拆解，否则留空","examples":[{{"en":"常用例句（使用查询语言）","zh":"中文翻译"}},{{"en":"另一条自然常用例句","zh":"中文翻译"}}]}}
例句需自然、简短、适合日常学习；不要在普通词的释义中讨论医学词根。"""
    with st.spinner("解析单词和例句中..."):
        text, error = chat(prompt, temperature=0.1, max_tokens=1200)
    if not text:
        st.session_state.word_info = f"解析失败：{error}"
        st.session_state.word_examples = []
        st.session_state.word_example_audios = []
        return
    info, examples = parse_word_details(text)
    st.session_state.word_info = info
    st.session_state.word_examples = examples
    audio_lang = {"English": "en", "Japanese": "ja", "French": "fr"}.get(lang_name, "en")
    tld = "co.uk" if audio_lang == "en" else None
    st.session_state.word_example_audios = [make_audio(item["en"], audio_lang, tld=tld) for item in examples]


def render_word_details(key_prefix):
    if st.session_state.word_info:
        st.info(st.session_state.word_info)
    if st.session_state.word_examples:
        st.markdown("**常用例句（英式发音）**")
        for index, example in enumerate(st.session_state.word_examples):
            st.markdown(f"{index + 1}. {example['en']}\n\n　{example.get('zh', '')}")
            audio = st.session_state.word_example_audios[index] if index < len(st.session_state.word_example_audios) else b""
            if audio:
                st.audio(audio, format="audio/mp3")
    if st.session_state.word_info and st.button("⭐ 收藏入生词本", key=f"save_{key_prefix}"):
        add_to_vocab(st.session_state.current_word, st.session_state.word_info)
        st.toast("已加入生词本！")


# ---- 模型可用性校验 ----
@st.cache_data(ttl=1800, show_spinner=False)
def list_free_models():
    """拉取 API-Inference 当前免费模型清单，失败返回空列表。"""
    try:
        r = requests.get(f"{BASE_URL}/models", timeout=10)
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]
    except Exception:
        return []


def resolve_model():
    """确认 MODEL_NAME 在免费清单内，否则按备选顺序兜底。返回 (可用模型, 提示语)。"""
    models = list_free_models()
    if not models:
        return MODEL_NAME, "⚠️ 无法获取免费模型清单（网络或接口异常），仍按配置的模型请求。"
    if MODEL_NAME in models:
        return MODEL_NAME, ""
    for m in MODEL_FALLBACKS:
        if m in models:
            return m, f"⚠️ 配置的 `{MODEL_NAME}` 已不在免费清单，本次临时改用 `{m}`。请把代码里的 MODEL_NAME 换掉。"
    return MODEL_NAME, f"⚠️ 配置的 `{MODEL_NAME}` 不在免费清单，且备选均不可用，请求大概率失败。"


def explain_error(e):
    """把 SDK 报错翻译成人话。"""
    s = str(e)
    low = s.lower()
    if "401" in s or "authentication" in low or "invalid api key" in low:
        return "鉴权失败：检查 .streamlit/secrets.toml 里的 API_KEY 是否为魔搭个人中心的 SDK Token。"
    if "404" in s or "model not found" in low or "does not exist" in low or "no such model" in low:
        return f"模型不存在或未开放免费推理（{s}）。只能用 /v1/models 清单里的模型 ID。"
    if "429" in s or "rate limit" in low or "quota" in low or "too many" in low:
        return f"触发限额或限流（{s}）。稍后重试，或换清单里的其他模型。"
    if "timeout" in low or "timed out" in low or "connection" in low:
        return f"请求超时或连接失败（{s}）。已自动重试 1 次仍不通，检查网络。"
    return s


def chat(prompt, temperature=0.1, max_tokens=3000, model=None):
    """统一的模型调用入口。返回 (文本, 错误信息)，二者必有其一为 None。"""
    if not client:
        return None, "未配置 API_KEY，请在 .streamlit/secrets.toml 里填写。"
    use_model = model or st.session_state.get("active_model") or MODEL_NAME
    payload = {"model": use_model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
    try:
        resp = client.chat.completions.create(**payload, extra_body={"reasoning_effort": "low"})
    except Exception as e:
        low = str(e).lower()
        if any(k in low for k in ("reasoning", "extra", "unknown field", "invalid_request", "400")):
            try:
                resp = client.chat.completions.create(**payload)
            except Exception as e2:
                return None, explain_error(e2)
        else:
            return None, explain_error(e)
    try:
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if text:
            return text, None
        if getattr(choice, "finish_reason", None) == "length":
            return None, f"输出被截断：思考过程耗尽了 {max_tokens} tokens。把 max_tokens 调大到 5000 再试。"
        return None, f"模型返回空内容（finish_reason={getattr(choice, 'finish_reason', 'unknown')}）。"
    except Exception as e:
        return None, f"解析返回结果失败：{e}"


# ---- 云端同步 ----
def progress_payload():
    return {"vocab": st.session_state.vocab, "raw_text": st.session_state.raw_text,
            "sentences": st.session_state.sentences, "idx": st.session_state.idx,
            "current_lang_name": st.session_state.current_lang_name}


def create_cloud_blob(data):
    """新建 JSONBlob，并返回服务端实际分配的 blob ID（同步码）。"""
    response = requests.post("https://jsonblob.com/api/jsonBlob", json=data, timeout=15)
    response.raise_for_status()
    location = response.headers.get("Location", "")
    match = re.search(r"/api/jsonBlob/([^/?#]+)", location)
    if match:
        return match.group(1)
    try:
        body = response.json()
        blob_id = body.get("id") or body.get("blobId")
        if blob_id:
            return str(blob_id)
    except (ValueError, AttributeError):
        pass
    raise RuntimeError("云端已响应，但没有返回存档 ID；请稍后重试。")


def save_to_cloud(sync_code, data):
    if not sync_code:
        return False, "请先生成同步码。"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sync_code):
        return False, "同步码格式无效。"
    try:
        response = requests.put(f"https://jsonblob.com/api/jsonBlob/{sync_code}", json=data, timeout=15)
        response.raise_for_status()
        return True, ""
    except requests.RequestException as e:
        return False, str(e)


def load_from_cloud(sync_code):
    if not sync_code or not re.fullmatch(r"[A-Za-z0-9_-]+", sync_code):
        return None
    try:
        response = requests.get(f"https://jsonblob.com/api/jsonBlob/{sync_code}", timeout=15)
        if response.status_code == 200:
            return response.json()
    except (requests.RequestException, ValueError):
        pass
    return None


def auto_save_progress():
    if st.session_state.sync_code:
        ok, error = save_to_cloud(st.session_state.sync_code, progress_payload())
        if not ok:
            st.warning(f"进度自动保存失败：{error}")


def add_to_vocab(word, info):
    if word and not any(v['word'] == word for v in st.session_state.vocab):
        st.session_state.vocab.append({"word": word, "info": info})
        cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False), expires_at=None)
        auto_save_progress()


# 解析当前应使用的模型（每轮只查一次清单，带 30 分钟缓存）
active_model, model_note = resolve_model()
st.session_state["active_model"] = active_model

# ================= 3. 侧边栏：生词本与云同步 =================
with st.sidebar:
    st.caption(f"🧠 当前模型：`{active_model}`")
    if model_note:
        st.warning(model_note)

    with st.expander("☁️ 跨设备同步 (可选)"):
        if not st.session_state.sync_code:
            if st.button("生成专属同步码"):
                try:
                    st.session_state.sync_code = create_cloud_blob(progress_payload())
                    st.success("同步码已生成，当前进度已上传。请保存同步码以便跨设备恢复。")
                    st.rerun()
                except Exception as e:
                    st.error(f"创建云端存档失败：{e}")
        if st.session_state.sync_code:
            st.success(f"同步码：`{st.session_state.sync_code}`")
            input_code = st.text_input("粘贴码回车", value=st.session_state.sync_code)
            if input_code != st.session_state.sync_code:
                st.session_state.sync_code = input_code.strip()
                st.rerun()
            col_sync1, col_sync2 = st.columns(2)
            with col_sync1:
                if st.button("⬆️ 上传", use_container_width=True):
                    ok, error = save_to_cloud(st.session_state.sync_code, progress_payload())
                    st.success("已上传！") if ok else st.error(f"上传失败：{error}")
            with col_sync2:
                if st.button("⬇️ 下载", use_container_width=True):
                    cloud_data = load_from_cloud(st.session_state.sync_code)
                    if cloud_data and isinstance(cloud_data, dict):
                        st.session_state.vocab = cloud_data.get("vocab", [])
                        st.session_state.raw_text = cloud_data.get("raw_text", "")
                        st.session_state.sentences = cloud_data.get("sentences", [])
                        st.session_state.current_lang_name = cloud_data.get("current_lang_name", "英语 (English)")
                        max_idx = max(0, len(st.session_state.sentences) - 1)
                        st.session_state.idx = max(0, min(int(cloud_data.get("idx", 0)), max_idx))
                        if st.session_state.sentences:
                            language_code = {"英语 (English)": "en", "日语 (日本語)": "ja", "法语 (Français)": "fr"}.get(st.session_state.current_lang_name, "en")
                            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang=language_code)
                        st.success("存档已恢复！")
                        st.rerun()
                    else:
                        st.error("云端暂无存档，或同步码无效。")

    st.divider()
    st.header("📖 我的生词本")

    # 搜索框右侧的放大镜按钮提交；回车也可直接搜索。
    with st.form("manual_word_search", clear_on_submit=False):
        search_col, button_col = st.columns([6, 1])
        with search_col:
            search_word = st.text_input("手动搜索单词", label_visibility="collapsed", placeholder="输入单词搜索…")
        with button_col:
            search_submitted = st.form_submit_button("🔍", help="搜索单词", use_container_width=True)

    if search_submitted and search_word.strip():
        word = re.sub(r"[^\w'-]", "", search_word.strip()).lower()
        if word:
            st.session_state.current_word = word
            st.session_state.word_source = "search"
            st.session_state.word_info = "查询中..."
            st.session_state.word_examples = []
            set_word_pronunciations(word, "en")
            lookup_word_details(word)

    # 搜索结果直接在侧边栏展示，不必先导入阅读文本
    if st.session_state.word_source == "search" and st.session_state.current_word:
        st.markdown(f"### {st.session_state.current_word}")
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
        render_word_details("searched_word")

    if not st.session_state.vocab:
        st.caption("暂无生词，阅读时点击单词右侧的 ⭐ 收藏。")
    else:
        for i, v in enumerate(reversed(st.session_state.vocab)):
            with st.expander(f"⭐ {v['word']}"):
                st.caption(v['info'].replace("\n", " "))
                if st.button("🗑️ 删除", key=f"del_{i}"):
                    st.session_state.vocab.remove(v)
                    cookie_manager.set("my_vocab", json.dumps(st.session_state.vocab, ensure_ascii=False))
                    auto_save_progress()
                    st.rerun()

# ================= 4. 主界面 =================
col_lang, col_lock = st.columns([2, 1])
with col_lang:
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
                text, err = chat(f"翻译成中文：\n{raw_text}", max_tokens=4000)
                if text:
                    st.success("翻译完成：")
                    st.write(text)
                else:
                    st.error(f"翻译失败，原因：{err}")

if not st.session_state.is_locked:
    if st.button("导入并开始逐句听", use_container_width=True):
        sents = split_sentences(raw_text)
        if sents:
            st.session_state.sentences = sents
            st.session_state.idx = 0
            st.session_state.audio_bytes = make_audio(sents[0], lang=lang_code)
            st.session_state.autoplay = True
            st.session_state.word_info, st.session_state.current_word = "", ""
            auto_save_progress()
            st.rerun()

# 阅读区
if st.session_state.sentences:
    idx = min(st.session_state.idx, len(st.session_state.sentences) - 1)
    st.session_state.idx = idx
    sent = st.session_state.sentences[idx]
    st.progress((idx + 1) / len(st.session_state.sentences))
    st.caption(f"第 {idx + 1} / {len(st.session_state.sentences)} 句")

    words = sent.split()
    cols = st.columns(3)
    for i, w in enumerate(words):
        clean_w = re.sub(r"[^\w'-]", "", w).lower()
        with cols[i % 3]:
            if st.button(w, key=f"w_{idx}_{i}", use_container_width=True):
                st.session_state.current_word = clean_w
                st.session_state.word_source = "reader"
                st.session_state.word_info = "查询中..."
                st.session_state.word_examples = []
                st.session_state.word_example_audios = []
                set_word_pronunciations(clean_w, lang_code)
                if lang_code == "en":
                    st.session_state.audio_bytes = st.session_state.word_audio_uk or st.session_state.word_audio_us
                else:
                    st.session_state.audio_bytes = make_audio(w, lang=lang_code)
                st.session_state.autoplay = True
                lookup_word_details(clean_w, lang_name=lang_name, context=sent)
                st.rerun()

    st.divider()
    col_word, col_voice = st.columns([2, 1])
    with col_word:
        if st.session_state.current_word and st.session_state.word_source == "reader":
            st.markdown(f"### {st.session_state.current_word}")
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
            render_word_details("reader_word")

    with col_voice:
        if st.session_state.audio_bytes:
            audio_base64 = base64.b64encode(st.session_state.audio_bytes).decode("utf-8")
            autoplay_tag = "autoplay" if st.session_state.autoplay else ""
            ts = time.time() if st.session_state.autoplay else 0
            audio_html = f'<audio {autoplay_tag} controls style="width: 100%; margin-top:10px;"><source src="data:audio/mp3;base64,{audio_base64}#t={ts}"></audio>'
            components.html(audio_html, height=60)
            st.session_state.autoplay = False

    with st.expander("🗣️ 本句读法解析（连读/弱读/英文释义）"):
        st.caption("注意：TTS 是机器合成音。真实人类发音中的连读技巧需单独分析。")
        if st.button("🔍 生成解析"):
            if client:
                with st.spinner("正在分析发音现象..."):
                    prompt = f"""你是资深语言教练。请分析句子："{sent}"
请极简给出：
1. 发音技巧：(连读、失去爆破、弱读等，标明具体位置)
2. 意群停顿：(在哪里断句)
3. 英文释义：(用简单的英文解释这句的意思)"""
                    text, err = chat(prompt)
                    if text:
                        st.success(text)
                    else:
                        st.error(f"解析失败，原因：{err}")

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
            auto_save_progress()
            st.rerun()
    with c3:
        if st.button("下一句 ▶️", disabled=(idx >= len(st.session_state.sentences) - 1), use_container_width=True):
            st.session_state.idx = idx + 1
            st.session_state.audio_bytes = make_audio(st.session_state.sentences[st.session_state.idx], lang=lang_code)
            st.session_state.autoplay = True
            st.session_state.current_word = ""
            auto_save_progress()
            st.rerun()
else:
    st.info("👉 在上方粘贴文本，点击“导入并开始逐句听”。")
