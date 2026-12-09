# 기술 스택 (0단계 확정, 2026-12-07)

SPEC.md 2장의 "권장 기술 스택"을 그대로 확정했다. 아래 "단계에서 확정"이라고 적힌 것만 해당 단계에서 정한다.

## 한눈에 보기

| 부분 | 쓰는 것 | 이유 |
|---|---|---|
| 앱 코드 언어 | **Python 3.12** | 화면·엔진·다운로더를 한 언어로 통일. AI 라이브러리가 모두 파이썬 |
| 파이썬·패키지 관리 | **uv** | 파이썬 버전과 가상환경을 빠르게 만들고 지움. 앱에도 넣어서 사용자 컴퓨터에 AI 엔진 환경을 만들 때 씀 |
| 화면 (GUI) | **PySide6** (Qt 6) | Windows·Mac 같은 코드. 라이트·다크 모드, 트레이 지원 |
| 로그인 창 | **QtWebEngine** (PySide6 포함) | 사이트의 실제 로그인 페이지를 앱 안에서 띄움 |
| STT 엔진 로컬 서버 | **FastAPI + Uvicorn** (+ websockets) | GUI와 Premiere 플러그인이 같은 API(HTTP/WebSocket)를 씀. 1단계에서 테스트 서버로 연결 확인 |
| 비밀 정보 저장 | **keyring** | Mac 키체인 / Windows 자격 증명 관리자 |
| 오디오 처리 | **ffmpeg** (외부 프로그램) | 다운로더와 자막 생성이 함께 씀. 기능을 설치할 때 함께 받음 |
| 다운로드 도구 | **yt-dlp**, **streamlink** | 전용 가상환경에 설치 → 공식 최신 버전으로 바로 업데이트 가능. YouTube용 JS 실행 도구(Deno 등)는 10-1단계에서 확인 |
| Premiere 플러그인 | **JavaScript (UXP)**, manifest v5, Premiere Pro 25.6+ | 별도 빌드 도구 없이 순수 JS. `manifest.json`은 `app-identity.toml`에서 만들어 넣음 |
| 자동 테스트 | **pytest** (+ 화면 테스트는 9단계에서 pytest-qt) | 개발용: **mini-racer**(플러그인 JS를 V8 엔진으로 실행해 시험), **httpx2**(서버 API 시험) |
| 자동 테스트(Windows) | **GitHub Actions** Windows 가상 컴퓨터 | 2단계부터. Mac은 Claude가 개발용 Mac에서 직접 돌림 |
| 실행 파일 만들기 | **PyInstaller** (폴더 방식) | 12단계에서 확정 |
| 설치 프로그램 | Windows: **Inno Setup** (기능 선택 지원) / Mac: 12단계에서 확정 (.pkg 선택 설치 또는 앱 첫 실행 시 기능 선택) | 12단계에서 확정 |

## 프로그램이 돌아가는 모습

```
앱 (하나의 실행 파일, PySide6)
 ├─ 화면: 다운로더 탭 / 자막 생성 탭 (설치된 기능만)
 ├─ STT 엔진 서버 (FastAPI) ← 따로 실행되는 부속 프로그램, 127.0.0.1에서만 접속
 │    │                       ← Premiere 플러그인도 여기로 요청
 │    └─ AI 작업 프로세스: 자막 AI 가상환경에서 실행
 │         └─ Whisper 환경 (= whisperx: 말소리 찾기·받아 적기·단어 정렬·화자 구분)
 └─ 다운로드 도구 환경 (yt-dlp, streamlink)
```

- 앱 자체 환경에는 torch 같은 무거운 AI 라이브러리를 넣지 않는다. 자막 AI 환경은 `자막 생성`을 설치할 때 앱에 들어 있는 uv가 자동으로 만든다 (SPEC.md 5장).
- 각 AI 엔진 환경의 파이썬 버전은 그 엔진이 잘 도는 버전으로 2·4단계에서 정한다 (uv가 알아서 받음).
- 엔진 서버를 어떻게 띄우고 끄는지(같은 실행 파일을 엔진 모드로 실행 등)는 8단계에서 확정.

## AI 엔진 환경 (2단계 확정, 2026-12-07)

| 항목 | 정한 것 |
|---|---|
| 환경 정의 | `src/clipcaption/engine/env_definitions/<엔진>/pyproject.toml` + `uv.lock` — 버전을 전부 고정. 사용자 컴퓨터에서 `uv sync --frozen` 으로 똑같이 설치 |
| 설치 위치 | 저장 폴더 안 `engines/<엔진>/` (가상환경), `python/` (uv 가 받은 파이썬), `cache/uv/` (설치 파일 캐시) — 컴퓨터에 원래 있던 파이썬은 쓰지 않음 (`UV_PYTHON_PREFERENCE=only-managed`) |
| 모델 위치 | 저장 폴더 안 `models/huggingface/`, `models/torch/`, `models/nltk/`. 이미 받아 둔 모델은 인터넷에 묻지 않고 바로 씀 |
| 앱 ↔ AI 연결 | 앱이 ffmpeg 로 16kHz 모노 WAV 를 뽑고 → 엔진 환경의 파이썬으로 `engine/workers/<엔진>_worker.py` 를 실행. 요청은 JSON 파일, 진행 상황은 표준 출력 한 줄에 JSON 하나, 결과는 JSON 파일. 작업 프로세스는 앱 코드를 불러오지 않는다 |
| WhisperX | **whisperx 3.8.6**, Python 3.12, torch 2.8.0, faster-whisper 1.2.1 (CTranslate2 4.9.2), pyannote-audio 4.2.0. 정확도 우선 정밀도: CPU·Mac 그래픽카드 `float32`, NVIDIA 그래픽카드 `float16` (int8 안 씀). 받아 적기 후보 5개 비교(`beam_size=5`) |
| 실행 방식 (4단계) | `engine/accel.py` 가 컴퓨터를 살펴 자동으로 고른다 (SPEC.md 3장 표). Mac: 받아 적기·말소리 찾기는 Mac 그래픽카드(CTranslate2·torch 의 MPS), 단어 정렬은 CPU. Windows + NVIDIA: 모두 CUDA. 그 밖: CPU. 그래픽카드가 실패하면 작업 프로세스가 그 단계를 CPU 로 다시 한다 |
| 부품 묶음 (4단계) | `env_definitions/whisperx/pyproject.toml` 의 `cpu` / `cuda` (함께 못 고름, 안 고르면 `cpu` 와 같음). `cuda` 는 Windows 에서 torch·torchaudio·torchvision 을 `download.pytorch.org/whl/cu128` (CUDA 12.8) 것으로 받는다. CTranslate2 는 그 torch 에 든 cuBLAS·cuDNN 을 같이 쓴다 (작업 프로세스가 torch 의 lib 폴더를 DLL 찾는 곳에 넣음). 설치 표시(`.installed.json`)에 고른 묶음을 적어, 그래픽카드가 바뀌면 다시 받아야 함을 안다 |
| WhisperX 모델 | 음성 인식: Whisper **large-v3** 하나 (`Systran/faster-whisper-large-v3`, SPEC.md 3장 — 고르는 옵션 없음). 단어 정렬: WhisperX 기본값 (한국어 `kresnik/wav2vec2-large-xlsr-korean`). 정렬 모델이 없는 언어는 Whisper 자체 단어 시간으로 자막을 만든다. 음성 구간 감지(VAD) 모델은 WhisperX 안에 들어 있어 따로 받지 않음 |
| WhisperX 처리 순서 | ① WhisperX 음성 구간 감지(pyannote)로 30초 이하 묶음 → ② faster-whisper `BatchedInferencePipeline` 으로 묶음들을 한꺼번에 인식, **시간 표시 켬**(`without_timestamps=False`, `word_timestamps=True`) → ③ 문장마다 그 시간 안에서만 `whisperx.align`(wav2vec2). WhisperX 기본(시간 표시 끔 + 30초 묶음 전체 정렬)은 게임 소리가 많은 영상에서 자막이 수 초~13초 어긋나서 바꿈 (SPEC.md 3장 "2단계 확인") → ④ (5단계) 말소리 구간인데 받아 적은 말이 없는 곳을 따로 다시 받아 적어 '후보'로 → ⑤ (5단계, 켰을 때) pyannote 화자 구분 → ⑥ 단어마다 말소리일 확률(VAD 점수). 후보를 쓸지·지어낸 말 거르기·단어에 화자 붙이기는 앱이 한다 (`engine/speechcheck.py`, `engine/speakers.py` — AI 없이 다시 만들 수 있게) |
| 화자 구분 모델 (5단계) | `pyannote/speaker-diarization-community-1` (WhisperX 3.8 기본, pyannote-audio 4.x). Hugging Face 에서 약관 동의 + 토큰이 있어야 처음 받을 수 있고, 받은 뒤에는 토큰 없이도 쓴다. 토큰은 OS 보안 저장소(keyring)에만 저장하고 작업 프로세스에는 환경 변수로만 넘긴다 (요청 파일·로그에 남지 않게) |
| 처음 받는 용량 (WhisperX) | 환경 약 1.1GB + large-v3 약 2.9GB + 한국어 정렬 모델 약 1.2GB (Mac, 2026-12-08 실측). Windows + NVIDIA 는 CUDA용 torch 때문에 환경이 약 3GB 더 크다 (13단계에서 실측) |
| 검토했지만 넣지 않은 실행 프로그램 (4단계) | whisper.cpp (Windows AMD·Intel Vulkan 후보) — CPU 의 faster-whisper 와 글자가 10.7% 달라서. mlx-whisper (Mac 후보) — 후보 하나만 보는 받아 적기뿐이라서. 자세히는 SPEC.md 3장 "4단계 확인" |

- **외부 전송 차단 (규칙 7)**: pyannote-audio 4.x 는 기본값으로 사용 통계를 `otel.pyannote.ai` 로 보낸다. 작업 프로세스가 AI 라이브러리를 불러오기 전에 `PYANNOTE_METRICS_ENABLED=false`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` 로 끈다 (자동 테스트로 확인). 버전을 올릴 때마다 새 라이브러리에 통계 전송이 생겼는지 확인한다.
- 버전 올리기: `env_definitions/whisperx/` 에서 `uv lock --upgrade-package whisperx` → 자동 테스트 → 테스트 영상으로 실제 실행.

## 라이선스: MIT

이 프로그램 코드는 **MIT 라이선스**로 공개한다. 쓰는 오픈소스가 모두 MIT와 함께 쓸 수 있는 라이선스다.

| 오픈소스 | 라이선스 | MIT와 같이 쓸 때 주의 |
|---|---|---|
| Python | PSF | 없음 |
| PySide6 / Qt / QtWebEngine | LGPLv3 | Qt 파일을 앱에 묶을 때 **따로 교체 가능한 파일로 둔다** (PyInstaller 폴더 방식이면 자동으로 충족). 오픈소스 고지에 포함 |
| FastAPI / Uvicorn / websockets | MIT / BSD-3 / BSD-3 | 없음 |
| mini-racer, httpx2 (개발·테스트용, 앱에 넣지 않음) | ISC / BSD-3 | 없음 |
| keyring | MIT | 없음 |
| uv | MIT 또는 Apache-2.0 | 없음 |
| PyInstaller | GPLv2 + 예외 조항 | 만든 실행 파일은 어떤 라이선스로든 배포 가능 |
| yt-dlp / streamlink | Unlicense / BSD-2 | 없음 |
| ffmpeg | LGPL 또는 GPL (빌드에 따라) | 우리 코드에 넣지 않고 **설치할 때 따로 받는 별도 프로그램**으로만 실행 → 우리 코드 라이선스에 영향 없음 |
| Whisper large-v3 모델(OpenAI), faster-whisper, CTranslate2 | MIT | 없음 (whisper.cpp·mlx-whisper는 4단계에서 넣지 않기로 함) |
| WhisperX | BSD-2 | 없음 |
| PyTorch | BSD-3 | 없음 |
| pyannote (화자분리) | 코드 MIT, 화자 구분 모델 `speaker-diarization-community-1` 은 CC-BY-4.0 (Hugging Face 에서 약관 동의 필요) | 모델은 사용자가 직접 동의하고 받음 (SPEC.md 4.1). CC-BY 이므로 오픈소스 고지에 출처(pyannote)를 적는다 (12단계) |
| Inno Setup | Inno Setup License (무료) | 없음 |

- 언어별 정렬 모델(WhisperX가 쓰는 wav2vec2 등)은 모델마다 라이선스가 다르다 → 8단계에서 manifest에 모델을 넣을 때 확인한다 (4단계에서는 새 모델을 넣지 않음 — Mac 가속도 같은 모델 파일).
- 12단계에서 앱 "정보 → 오픈소스 라이선스 고지" 목록을 만들 때, 실제로 넣은 버전 기준으로 위 표를 다시 확인한다.

## 이름과 내부 ID

- 사용자에게 보이는 이름과 고정 내부 ID는 모두 [`app-identity.toml`](../app-identity.toml)에 있다 (각 값 옆에 설명).
- 내부 코드명은 **`clipcaption`** — 이름(Pistachio kirinuki)이 나중에 바뀌어도 그대로 둔다.
- 엔진 포트 후보도 같은 파일에 고정해 두었다 (1단계 연결 시험부터 이 값을 쓴다).
