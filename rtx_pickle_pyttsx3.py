import os
import re
import tempfile
import numpy as np
import scipy.signal as signal
import noisereduce as nr
import gradio as gr
import pyttsx3
from faster_whisper import WhisperModel
from openai import OpenAI
from duckduckgo_search import DDGS

# 실행 전에 설정을 확인해 불필요한 모델 로딩을 피합니다.
if not os.environ.get("UNSLOTH_API_KEY"):
    raise SystemExit("UNSLOTH_API_KEY 환경 변수에 Unsloth API 키를 설정하세요.")

# 1. RTX A4000 CUDA 음성 인식 (STT)
stt_model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

# 2. Unsloth 로컬 API 연결 (Gemma-3-12B)
API_HOST = os.environ.get("UNSLOTH_API_HOST", "127.0.0.1")
API_PORT = os.environ.get("UNSLOTH_API_PORT", "8888")
client = OpenAI(
    base_url=f"http://{API_HOST}:{API_PORT}/v1",
    api_key=os.environ.get("UNSLOTH_API_KEY") or "UNSLOTH_API_KEY를_설정하세요"
)
MODEL_NAME = os.environ.get("UNSLOTH_MODEL_NAME", "unsloth/gemma-3-12b-it-GGUF")

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "너는 정확하고 친근한 한국어 AI 음성 비서야. "
        "제공된 [웹 검색 결과]와 확실한 사실만을 바탕으로 대답해. "
        "절대 없는 사실이나 허구를 지어내지 말고, 모르면 모른다고 솔직하게 말해. "
        "답변은 항상 1~3문장으로 간결하고 자연스러운 구어체로 대답해."
    )
}

def search_web(query):
    try:
        results = DDGS().text(query, region="kr-kr", max_results=3)
        if not results:
            return ""
        return "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception:
        gr.Warning("웹 검색에 실패했습니다. 검색 결과 없이 답변합니다.")
        return ""

def generate_local_tts(text):
    clean_text = re.sub(r'[*#`~_>-]', '', text).strip()
    if not clean_text:
        return None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    engine = pyttsx3.init()
    engine.setProperty("rate", 185)  # 말하기 속도 설정
    for voice in engine.getProperty("voices"):
        if "Korean" in voice.name or "KR" in voice.id or "Heami" in voice.name:
            engine.setProperty("voice", voice.id)
            break
    engine.save_to_file(clean_text, tmp.name)
    engine.runAndWait()
    engine.stop()
    return tmp.name


def resample_to_16k(audio_tuple):
    sr, data = audio_tuple
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        target_len = int(len(data) / sr * 16000)
        data = np.interp(
            np.linspace(0, len(data), target_len, endpoint=False),
            np.arange(len(data)),
            data
        ).astype(np.float32)
    return data

# 3중 잡음 제거 함수 (주파수 필터 + 스펙트럼 노이즈 제거)
def clean_audio_noise(audio_16k, noise_profile=None, enable_nr=True):
    if len(audio_16k) < 1600:
        return audio_16k
    # 1단계: 사람 목소리 대역(100Hz ~ 7500Hz) 외 저주파/고주파 잡음 차단
    sos = signal.butter(4, [100, 7500], btype="bandpass", fs=16000, output="sos")
    filtered = signal.sosfilt(sos, audio_16k).astype(np.float32)

    # 2단계: 배경 소음 프로파일 기반 노이즈 감소
    if enable_nr:
        try:
            if noise_profile is not None and len(noise_profile) >= 4000:
                filtered = nr.reduce_noise(
                    y=filtered, sr=16000, y_noise=noise_profile, prop_decrease=0.85, stationary=True
                )
            else:
                filtered = nr.reduce_noise(
                    y=filtered, sr=16000, prop_decrease=0.80, stationary=True
                )
        except Exception:
            pass
    return filtered.astype(np.float32)

def run_ai_pipeline(audio_16k, noise_profile, enable_nr, use_search, chat_history, state_messages):
    if not state_messages:
        state_messages = [SYSTEM_PROMPT.copy()]

    # 잡음 제거 수행 후 음성 인식 (VAD 필터 포함)
    cleaned_audio = clean_audio_noise(audio_16k, noise_profile, enable_nr)
    segments, _ = stt_model.transcribe(
        cleaned_audio,
        language="ko",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500)
    )
    user_text = "".join([segment.text for segment in segments]).strip()
    if not user_text:
        return chat_history, None, state_messages

    # 실시간 웹 검색
    prompt_content = user_text
    if use_search:
        search_info = search_web(user_text)
        if search_info:
            prompt_content = f"질문: {user_text}\n\n[웹 검색 결과]:\n{search_info}"

    state_messages.append({"role": "user", "content": prompt_content})
    chat_history = chat_history + [{"role": "user", "content": user_text}]

    # AI 답변 생성
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME, messages=state_messages, max_tokens=250, temperature=0.3
        )
        ai_text = (response.choices[0].message.content or "").strip()
        if not ai_text:
            raise ValueError("빈 응답")
    except Exception:
        state_messages.pop()
        gr.Warning("AI 응답에 실패했습니다. 서버, 모델과 API 키를 확인해 주세요.")
        return chat_history, None, state_messages
    state_messages[-1]["content"] = user_text
    state_messages.append({"role": "assistant", "content": ai_text})
    chat_history = chat_history + [{"role": "assistant", "content": ai_text}]

    # 음성 합성
    try:
        audio_out = generate_local_tts(ai_text)
    except Exception:
        audio_out = None
        gr.Warning("음성 합성에 실패했습니다. 텍스트 답변을 확인해 주세요.")
    return chat_history, audio_out, state_messages

def stream_voice_chat(new_chunk, stream_state, sensitivity, enable_nr, use_search, chat_history, state_messages):
    if new_chunk is None:
        return stream_state, chat_history, gr.skip(), state_messages

    chunk_16k = resample_to_16k(new_chunk)
    
    # 실시간 스트리밍 중 저주파 웅웅거림 1차 필터링 후 볼륨 측정
    sos = signal.butter(2, [120, 7000], btype="bandpass", fs=16000, output="sos")
    filtered_chunk = signal.sosfilt(sos, chunk_16k).astype(np.float32)
    rms = np.sqrt(np.mean(filtered_chunk**2))

    SILENCE_LIMIT_SEC = 1.2

    if stream_state is None:
        stream_state = {
            "buffer": np.array([], dtype=np.float32),
            "noise_sample": np.array([], dtype=np.float32),
            "speaking": False,
            "silence_sec": 0.0
        }

    chunk_sec = len(chunk_16k) / 16000.0

    if rms > sensitivity:
        stream_state["speaking"] = True
        stream_state["silence_sec"] = 0.0
        stream_state["buffer"] = np.concatenate([stream_state["buffer"], chunk_16k])
    else:
        if not stream_state["speaking"]:
            # 말하기 전 조용한 구간의 배경 소음을 최대 1초간 수집 (잡음 학습용)
            ns = np.concatenate([stream_state["noise_sample"], chunk_16k])
            stream_state["noise_sample"] = ns[-16000:]
        else:
            stream_state["silence_sec"] += chunk_sec
            stream_state["buffer"] = np.concatenate([stream_state["buffer"], chunk_16k])

            if stream_state["silence_sec"] >= SILENCE_LIMIT_SEC:
                full_audio = stream_state["buffer"]
                noise_prof = stream_state["noise_sample"]
                stream_state = {
                    "buffer": np.array([], dtype=np.float32),
                    "noise_sample": noise_prof,
                    "speaking": False,
                    "silence_sec": 0.0
                }
                chat_history, audio_out, state_messages = run_ai_pipeline(
                    full_audio, noise_prof, enable_nr, use_search, chat_history, state_messages
                )
                return stream_state, chat_history, audio_out, state_messages

    return stream_state, chat_history, gr.skip(), state_messages

with gr.Blocks(title="실시간 한국어 AI 음성 비서") as demo:
    gr.Markdown("## 🎙️ 실시간 한국어 AI 음성 비서 (로컬 TTS + 선택형 웹 검색)")
    gr.Markdown("💡 **사용법:** 아래 **녹음(Record) 버튼을 한 번만 눌러 켜두세요.** 말을 멈추면 약 1.2초 뒤 응답 처리를 시작합니다. 웹 검색과 외부 공유는 인터넷이 필요합니다.")
    
    state_messages = gr.State([])
    stream_state = gr.State(None)
    
    with gr.Row():
        enable_nr = gr.Checkbox(value=True, label="🔇 AI 배경 잡음 제거 사용")
        use_search = gr.Checkbox(value=True, label="🔍 실시간 인터넷 검색 사용")
        sensitivity = gr.Slider(
            minimum=0.005, maximum=0.05, value=0.015, step=0.002,
            label="🎚️ 소음 차단 민감도 (시끄러운 곳이면 오른쪽으로 올리세요)"
        )
        
    chatbot = gr.Chatbot(height=400)
    clear_button = gr.Button("🗑️ 대화 초기화")
    
    with gr.Row():
        mic_stream = gr.Audio(
            sources=["microphone"],
            streaming=True,
            label="실시간 마이크 (한 번만 눌러 켜두세요)"
        )
        audio_output = gr.Audio(label="AI 음성 답변", autoplay=True)

    clear_button.click(
        fn=lambda: ([], None, None, []),
        outputs=[chatbot, audio_output, stream_state, state_messages],
    )

    mic_stream.stream(
        fn=stream_voice_chat,
        inputs=[mic_stream, stream_state, sensitivity, enable_nr, use_search, chatbot, state_messages],
        outputs=[stream_state, chatbot, audio_output, state_messages],
        show_progress="hidden"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
