# 🎙️ 연구일지 | 로컬 GPU 기반 한국어 음성 비서

### 제한된 노트북 메모리에서 시작해, GPU 서버와 브라우저를 연결하기까지

> **연구 질문**  
> 제한된 메모리의 노트북에서 시작한 한국어 음성 대화를 GPU 워크스테이션과 브라우저로 나누어 구현할 수 있을까?

[프로젝트 코드와 README](./README.md) · [Notion 프로젝트 페이지](https://clover-fear-67b.notion.site/GPU-AI-445a47bd4a8f8004921dc6502a08ea6a)

---

## 프로젝트 한눈에 보기

| | 내용 |
| --- | --- |
| **문제** | 16GB 통합 메모리의 Mac에서 대형 모델과 긴 문맥을 시험할 때 스왑으로 응답이 느려짐 |
| **접근** | STT와 LLM을 Windows GPU 서버로 옮기고 브라우저를 음성 입출력 창구로 사용 |
| **결과** | Windows에서 처리하고 Mac 브라우저에서 음성을 주고받는 프로토타입을 시험 |
| **핵심 기술** | Python · Gradio · faster-whisper · CUDA · Unsloth · Gemma · pyttsx3 |
| **기록 범위** | 제공된 구축 일지 기반. 별도의 재현 실험이나 성능 검증은 수행하지 않음 |

## 01 · 배경과 목표

음성 인식(STT), 언어 모델(LLM), 음성 합성(TTS)을 연결해 한국어로 대화하는 비서를 만들고자 했다. 연산은 GPU 서버에 맡기고 MacBook이나 모바일은 브라우저로 접속하는 구조를 목표로 했다.

```text
브라우저 녹음 / 파일 업로드
           ↓
faster-whisper (STT) → 로컬 Gemma API → pyttsx3 / SAPI5
                                          ↓
                                    브라우저 재생
```

| 단계 | 구성 | 역할 |
| --- | --- | --- |
| 서버 | Windows 11 · RTX A4000 16GB | 추론 및 웹 인터페이스 실행 |
| 음성 인식 | faster-whisper large-v3-turbo · CUDA | 한국어 음성을 텍스트로 변환 |
| 응답 생성 | Gemma-3-12B-it GGUF · Unsloth | 로컬 API로 답변 생성 |
| 음성 합성 | pyttsx3 · Windows SAPI5 | 응답 텍스트를 로컬 음성으로 변환 |
| 접속 | Gradio · Gradio Share | 브라우저 UI 및 임시 HTTPS 공유 |

## 02 · 진행 과정

**1. 메모리 한계 확인**  
Apple Silicon Mac의 16GB 통합 메모리에서 30B 모델과 긴 문맥을 시험했다. 사용 기록에는 시스템 메모리 점유와 스왑으로 속도가 저하됐다고 남아 있다.

**2. 경량 프로토타입**  
초기 실험에서는 더 작은 모델과 mlx-whisper, Edge TTS로 음성 대화 흐름을 시험했다. 현재 음성 합성은 pyttsx3를 사용한다.

**3. GPU 서버 이전**  
Windows RTX A4000 환경으로 옮길 당시 faster-whisper CUDA와 Qwen2.5-Coder-14B GGUF, Unsloth 로컬 API를 연결했다. 이후 Gemma-3-12B로 전환했다. Gradio의 `gr.State`로 대화 상태를 세션별로 분리했다.

**4. 기기 간 접속**  
Gradio Share를 사용해 Windows 서버에서 처리하고 Mac 브라우저에서 음성을 주고받는 구성을 시험했다.

## 03 · 문제 해결

| 관찰한 문제 | 당시 대응 |
| --- | --- |
| 메모리 부족과 스왑 | 경량 모델을 시험하고 GPU 서버로 이전 |
| 프로세스 중복과 포트 충돌 | 기존 Unsloth 프로세스 종료 후 재실행 |
| 브라우저 마이크 접근 문제 | localhost로 접속하고 파일 업로드를 대체 입력으로 지원 |
| 터널 연결 오류 | Gradio Share로 변경 |
| Python 및 av 호환 문제 | Python 3.12 가상환경과 soundfile·NumPy 전처리 사용 |
| CUDA DLL 탐색 실패 | CUDA 관련 DLL 폴더를 PATH에 추가 |

각 대응은 당시 작업 기록이며, 모든 환경에서 같은 원인이나 해결책이 적용된다는 뜻은 아니다.

## 04 · 결과와 배운 점

사용자 기록에 따르면 Windows GPU 서버와 Mac 브라우저 사이에서 음성 대화를 시험했다. 모델의 크기와 컨텍스트 길이를 실제 사용 가능한 메모리와 함께 고려해야 했고, 서버와 클라이언트를 분리해 가벼운 기기에서도 접근하는 구조를 경험했다.

현재 구현은 **마이크 청크를 모아 발화 종료 후 처리하는 프로토타입**이다. STT·LLM과 pyttsx3 음성 합성은 로컬 구성이며 웹 검색과 공유 터널은 인터넷에 의존한다. pyttsx3 코드의 Windows 실행은 별도 확인이 필요하다. 원본에 적힌 STT 약 0.2~0.3초는 입력 길이와 측정 조건이 없어 재현 가능한 일반 성능 수치로 보기 어렵다.

## 05 · 다음 연구

- [ ] 패키지·드라이버 버전과 실행 환경 기록
- [ ] 녹음 길이별 STT·LLM·TTS 및 전체 응답 시간 반복 측정
- [ ] 동시 접속, GPU 메모리 사용량과 임시 파일 정리 검증
- [ ] 외부 공유 전 인증·접근 제어 마련
- [ ] Windows SAPI5 한국어 음성 선택과 WAV 재생 검증

---

📂 [프로젝트 저장소](https://github.com/onechamp965/korean-local-gpu-voice-assistant) · 📝 [Notion에서 보기](https://clover-fear-67b.notion.site/GPU-AI-445a47bd4a8f8004921dc6502a08ea6a)
