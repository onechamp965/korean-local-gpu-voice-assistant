# 🎙️ 로컬 GPU 기반 한국어 음성 비서 구축기

Mac에서 시작한 음성 비서 프로토타입을 Windows GPU 서버로 옮기고, 브라우저에서 한국어 음성 대화를 시도한 학습 기록입니다. 사용자가 제공한 작업 일지를 바탕으로 정리했으며, 이 문서를 작성하면서 해당 장비에서 재실행하거나 성능을 측정하지는 않았습니다.

<img width="1521" height="735" alt="스크린샷 2026-12-30 오전 10 13 44" src="https://github.com/user-attachments/assets/bbc17347-754f-4655-b382-47448f6910bd" />

## 최종 시스템 사양과 공개 코드의 상태

아래는 사용자가 제공한 최종 구성 기록입니다. 현재 코드는 `pyttsx3`를 사용합니다. Edge TTS 코드는 초기 실험 기록으로 보존합니다. Windows SAPI5를 사용하는 버전은 제공된 코드를 바탕으로 편의 기능을 유지해 정리했으며, Windows에서 재실행하지 않았습니다.

| 구성 | 최종 사양 기록 | 현재 공개된 최신 코드 |
| --- | --- | --- |
| 서버·클라이언트 | Windows 11, RTX A4000 16GB 서버 / 브라우저 클라이언트 | Windows GPU와 Gradio 브라우저 접속 구성 |
| 음성 인식 | faster-whisper large-v3-turbo, CUDA float16, VAD | 동일 모델·CUDA·VAD; NumPy·SciPy 기반 오디오 처리 |
| 언어 모델 | Gemma-3-12B-it GGUF Q4_K_M, Unsloth 로컬 API | Gemma 모델 ID 설정; 양자화 파일은 서버에서 선택 |
| 음성 합성 | pyttsx3, Windows SAPI5, Microsoft Heami, rate 185 | `rtx_pickle_pyttsx3.py` — 현재 로컬 음성 합성 코드 |
| 외부 서비스 | 선택적 DuckDuckGo 검색, Gradio Share | 검색과 공유를 사용하며 인터넷 필요 |

최종 사양에서 음성 합성을 로컬로 수행하더라도, **웹 검색이나 외부 공유를 사용할 때는 인터넷이 필요합니다.** OS에 한국어 음성이 설치되어 있는지도 확인해야 합니다.

사용자 기록에는 Gemma Q4_K_M 약 7.3GB와 VRAM 전체 적재, STT 0.2~0.3초, TTS 0.05초가 제시되어 있습니다. 측정 조건·반복 횟수·입력 길이가 없어 재현 가능한 성능 결과로 확인되지는 않았습니다. temperature 0.3과 검색은 답변의 정확성을 보장하지 않습니다.

### 최종 사양의 주요 기능

- 마이크 스트리밍과 발화 후 약 1.2초 무음 감지로 응답 시작
- 음성 대역 필터와 배경 소음 기반 잡음 감소, 민감도 슬라이더
- DuckDuckGo 한국어 검색 결과 최대 3개를 선택적으로 참고
- Gradio 세션 상태를 통한 사용자별 대화와 오디오 버퍼 관리

잡음 제거와 세션 분리의 품질·동시 접속 안정성은 별도 검증이 필요합니다. 민감도 조절은 잡음 제거 단계가 아니라 발화 판정 임계값 설정입니다.

## 현재 프로젝트: pyttsx3 로컬 TTS

[현재 코드: pyttsx3](rtx_pickle_pyttsx3.py) · [문제 해결 기록](TROUBLESHOOTING.md)

최신 코드는 Gemma 3 12B, 마이크 스트리밍, 발화 종료 감지, 잡음 감소, 선택형 웹 검색과 대화 초기화 버튼을 제공합니다. 실시간 마이크 청크를 모아 말이 끝난 뒤 답하는 방식이며, 연속 양방향 동시 대화는 아닙니다. 이 버전은 제공된 코드를 바탕으로 환경 변수와 초기화 버튼을 추가한 것으로, Windows GPU에서 재실행하지 않았습니다.

### 모델과 서비스

- 언어 모델: [Unsloth Gemma 3 12B IT GGUF](https://huggingface.co/unsloth/gemma-3-12b-it-GGUF) — 양자화 파일과 이용 조건은 모델 페이지에서 확인하세요.
- 음성 인식: [faster-whisper](https://github.com/SYSTRAN/faster-whisper)에서 `large-v3-turbo`를 사용합니다.
- 음성 합성: **pyttsx3 / Windows SAPI5**, 한국어 음성(Heami 등), 속도 185.
- 웹 검색: DuckDuckGo 검색은 선택 기능이며 켜면 검색어가 외부 서비스로 전송됩니다.

### Windows 로컬 TTS 버전 실행

Python 3.12, NVIDIA 드라이버·호환 CUDA/cuDNN, Unsloth 서버와 Gemma 모델, Windows SAPI5 한국어 음성이 필요합니다. PowerShell에서 저장소 폴더로 이동해 실행하세요.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local-tts.txt
$env:UNSLOTH_API_KEY = "서버에서 발급한 키"
python rtx_pickle_pyttsx3.py
```

코드는 이름이나 ID에 Korean, KR 또는 Heami가 포함된 음성을 찾아 사용합니다. 찾지 못하면 시스템 기본 음성이 선택될 수 있습니다. **Windows 음성 선택·WAV 생성·브라우저 재생과 동시 요청은 아직 검증하지 않았습니다.** 현재 설정은 인증 없이 Gradio Share를 사용하므로 링크 접근을 주의하세요. 검색과 Gradio Share는 인터넷에 의존하며, 서버에서 두 스크립트를 동시에 실행하면 같은 포트가 충돌합니다.

<details>
<summary>이전 실험: Edge TTS 버전 (현재 사용하지 않음)</summary>



Python 3.12, 호환되는 NVIDIA 드라이버·CUDA/cuDNN, Unsloth 서버와 로드된 Gemma 모델이 필요합니다. 패키지 버전은 아직 고정·재현 검증되지 않았습니다. PowerShell에서 저장소 폴더로 이동한 뒤:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:UNSLOTH_API_KEY = "서버에서 발급한 키"
python rtx_pickle_latest.py
```

실행 전에 Unsloth API의 모델·주소·포트가 설정과 일치하는지 확인하세요. 필요하면 `UNSLOTH_API_HOST`, `UNSLOTH_API_PORT`, `UNSLOTH_MODEL_NAME` 환경 변수로 변경할 수 있습니다. CUDA DLL 오류가 나면 [문제 해결 기록](TROUBLESHOOTING.md)을 참고하세요. 이 실행 절차는 이 환경에서 검증하지 못했습니다.

브라우저에서 마이크 권한을 허용하고 녹음 버튼을 누르세요. 잡음 제거와 검색을 선택하고 민감도를 조절할 수 있습니다. 검색이나 API·음성 합성이 실패하면 경고가 표시됩니다. 검색 결과를 사용해도 답변을 사실로 단정하지 말고 확인하세요. 초기화 버튼은 대화와 녹음 상태를 초기화합니다. 이전 Edge TTS 코드에는 파일 업로드 입력이 없으며, 초기 코드는 파일 업로드를 지원합니다.

**외부 공개 주의:** 이전 Edge TTS 코드는 `share=True`와 `0.0.0.0`으로 실행하고 접속 인증이 없습니다. 링크를 가진 사용자가 서버를 사용할 수 있으므로 공유 전 접근 제어를 마련하세요. 임시 음성 파일 정리, 예외 처리 및 대화 길이 제한도 보완이 필요합니다.


</details>

## 프로젝트 목표

- STT → LLM → TTS를 연결해 한국어 음성 대화를 구현한다.
- 모델 추론은 GPU 서버에서 처리하고 MacBook이나 모바일 브라우저에서 접속한다.
- 외부 공유 링크를 통해 서로 다른 기기에서 사용해 본다.

```text
브라우저 마이크 → faster-whisper → Gemma (Unsloth API)
                                          ↓
브라우저 음성 재생 ← pyttsx3 / Windows SAPI5 ← 응답 텍스트
```

현재 버전은 마이크 입력을 모아 발화 종료 후 처리합니다. 검색과 외부 공유에는 인터넷이 필요하며, 연속적인 양방향 동시 대화나 종단 간 지연 시간은 확인되지 않았습니다. 서비스 정책이나 운영 환경에 따라 이용 가능성과 제한이 달라질 수 있습니다.

## 초기 프로토타입 환경과 구성 (과거 기록)

| 구성 | 사용한 기술 | 역할 |
| --- | --- | --- |
| 초기 환경 | Apple Silicon Mac, 통합 메모리 16GB | 모델과 음성 프로토타입 검증 |
| 서버 | Windows 11, NVIDIA RTX A4000, VRAM 16GB | 음성 인식·언어 모델 추론 및 웹 호스팅 |
| STT | faster-whisper, large-v3-turbo, CUDA float16 | 한국어 음성 인식 |
| LLM | Qwen2.5-Coder-14B-Instruct GGUF, Q4_K_M, Unsloth Studio | 로컬 OpenAI 호환 API를 통한 답변 생성 |
| 당시 TTS | Edge TTS, ko-KR-SunHiNeural | 초기 실험의 한국어 음성 합성 |
| 인터페이스 | Gradio, soundfile, NumPy | 브라우저 UI, 세션 상태, 오디오 전처리 |
| 공유 | Gradio Share | 임시 HTTPS 공유 링크 |

## 진행 과정

1. **Mac에서 모델 실험:** 30B 모델과 긴 컨텍스트를 시험했으나 16GB 통합 메모리 환경에서 스왑이 발생해 속도가 떨어졌다.
2. **경량 프로토타입:** 더 작은 모델과 mlx-whisper, Edge TTS를 이용해 음성 비서의 기본 흐름을 만들었다.
3. **GPU 서버 이전:** Windows의 RTX A4000으로 옮기고 STT를 CUDA 기반 faster-whisper로 변경했다. Gradio 상태를 사용해 접속자별 대화 기록을 분리했다.
4. **기기 간 접속:** Gradio 공유 링크를 이용해 Windows에서 처리하고 Mac 브라우저에서 음성을 주고받는 구성을 시험했다.

원본 일지에는 STT가 약 0.2~0.3초 걸렸고 14B 모델이 VRAM에 적재됐다는 경험이 기록되어 있습니다. 입력 길이, 측정 방법, 전체 응답 시간 및 동시 사용 조건이 없어 재현 가능한 벤치마크로 해석하기 어렵습니다.

## 문제 해결 기록

상세 원인과 대응은 [트러블슈팅 문서](TROUBLESHOOTING.md)를 참고하세요. Gemma·검색 연동은 최신 코드에 포함되어 있으며 초기 프로토타입과 구분합니다.

| 현상 | 당시 분석과 대응 |
| --- | --- |
| Unsloth 401 오류 및 포트 충돌 | 남아 있던 프로세스를 종료하고 다시 실행 |
| 에이전트 컨텍스트 한도 초과 | 컨텍스트 길이를 늘리고 세션 초기화 |
| Mac 패키지 설치 중 버전 오류 | 통합 패키지 대신 mlx-whisper 단독 설치 |
| 브라우저 마이크 접근 문제 | 로컬에서는 localhost 사용, 외부 접근에서는 파일 업로드도 지원 |
| Cloudflare 터널 연결 실패 | Gradio Share로 전환 |
| Windows에서 av 빌드 오류 | Python 3.12 가상환경 사용 |
| 오디오 디코딩 라이브러리 호환성 오류 | soundfile과 NumPy로 오디오 배열을 읽어 전달 |
| CUDA DLL을 찾지 못함 | 가상환경의 CUDA 관련 DLL 경로를 실행 환경의 PATH에 추가 |

위 내용은 당시의 해결 기록이며, 오류의 원인과 해결책이 모든 버전·환경에서 동일하다는 뜻은 아닙니다. 특히 업로드 지원은 마이크 권한 자체를 해결하는 방법이 아니라 대체 입력 경로입니다.

## 코드와 실행 시 참고 사항

[rtx_pickle_pyttsx3.py](rtx_pickle_pyttsx3.py)가 현재 pyttsx3 기반 코드입니다. 이전 실험 파일인 [rtx_pickle_latest.py](rtx_pickle_latest.py)는 이름과 달리 이전 Edge TTS 코드이며, [rtx_pickle.py](rtx_pickle.py)도 초기 버전입니다. Python 3.12, 호환되는 NVIDIA 드라이버·CUDA 라이브러리, Unsloth의 로컬 API와 모델이 필요하며, 현재 버전은 `numpy`, `scipy`, `noisereduce`, `gradio`, `pyttsx3`, `faster-whisper`, `openai`, `duckduckgo-search`를 사용합니다. 정확한 의존성 버전과 설치 절차는 원본에 없어 재현 검증이 필요합니다. API 키 자리표시자는 실제 키가 아니며, 실제 키는 코드나 저장소에 올리지 말고 환경 변수 등으로 관리해야 합니다.

현재 코드는 `share=True`와 `0.0.0.0`으로 실행하며 별도의 접속 인증이 없습니다. 외부 공유 전에 접근 제어와 사용량 제한을 마련하세요. 임시 음성 파일 정리, 예외 처리, 대화 길이 제한과 동시 요청 안정성도 추가 검증이 필요합니다. 원본 코드의 단순 보간 리샘플링은 고품질 오디오 변환을 보장하지 않습니다.

## 다음에 확인할 것

- 실제 설치 버전과 Windows 실행 절차 기록
- 녹음 길이별 STT·LLM·TTS 및 전체 응답 시간 측정
- 동시 접속과 VRAM 사용량 검증
- 인증, 임시 파일 정리, 예외 처리 보완
- Windows SAPI5 한국어 음성 선택, WAV 재생 및 오프라인 동작 검증
