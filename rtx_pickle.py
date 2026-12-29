# 초기 실험용 Edge TTS 버전: 현재 프로젝트 코드는 rtx_pickle_pyttsx3.py를 사용합니다.
import re
import asyncio
import tempfile
import numpy as np
import soundfile as sf
import gradio as gr
import edge_tts
from faster_whisper import WhisperModel
from openai import OpenAI

# 1. RTX A4000 CUDA 풀가속 음성 인식 (STT)
stt_model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

# 2. Unsloth 로컬 API 연결 (LLM)
API_HOST = "127.0.0.1"
API_PORT = "8888"
client = OpenAI(
    base_url=f"http://{API_HOST}:{API_PORT}/v1",
    api_key="YOUR_UNSLOTH_API_KEY"  # 실행 시 터미널에 발급된 sk-unsloth-... 키 입력
)
MODEL_NAME = "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF"

SYSTEM_PROMPT = {
    "role": "system",
    "content": "너는 친근하고 똑똑한 한국어 AI 음성 비서야. 답변은 항상 1~3문장으로 짧고 자연스러운 구어체로 대답해."
}

# 3. 음성 합성 (TTS)
async def generate_tts(text):
    clean_text = re.sub(r'[*#`~_>-]', '', text).strip()
    if not clean_text:
        return None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()
    communicate = edge_tts.Communicate(clean_text, "ko-KR-SunHiNeural")
    await communicate.save(tmp.name)
    return tmp.name

# 오디오 16kHz 리샘플링 (av 라이브러리 충돌 우회)
def load_audio_16k(audio_path):
    data, sr = sf.read(audio_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        duration = len(data) / sr
        target_len = int(duration * 16000)
        data = np.interp(
            np.linspace(0, len(data), target_len, endpoint=False),
            np.arange(len(data)),
            data
        ).astype(np.float32)
    return data

# 4. 실시간 음성 대화 파이프라인
def voice_chat(audio_path, chat_history, state_messages):
    if audio_path is None:
        return chat_history, None, state_messages
    if not state_messages:
        state_messages = [SYSTEM_PROMPT.copy()]

    audio_array = load_audio_16k(audio_path)
    segments, _ = stt_model.transcribe(audio_array, language="ko")
    user_text = "".join([segment.text for segment in segments]).strip()
    if not user_text:
        return chat_history, None, state_messages

    state_messages.append({"role": "user", "content": user_text})
    chat_history = chat_history + [{"role": "user", "content": user_text}]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=state_messages,
        max_tokens=250,
        temperature=0.7
    )
    ai_text = response.choices[0].message.content.strip()
    state_messages.append({"role": "assistant", "content": ai_text})
    chat_history = chat_history + [{"role": "assistant", "content": ai_text}]

    audio_out = asyncio.run(generate_tts(ai_text))
    return chat_history, audio_out, state_messages

with gr.Blocks(title="실시간 한국어 AI 음성 비서") as demo:
    gr.Markdown("## 🎙️ 실시간 한국어 AI 음성 비서")
    state_messages = gr.State([])
    chatbot = gr.Chatbot(height=400)
    with gr.Row():
        mic_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="마이크 녹음 또는 음성 파일 업로드"
        )
        audio_output = gr.Audio(label="AI 음성 답변", autoplay=True)

    mic_input.change(
        fn=voice_chat,
        inputs=[mic_input, chatbot, state_messages],
        outputs=[chatbot, audio_output, state_messages]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
