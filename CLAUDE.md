# CLAUDE.md

이 저장소는 영상 다운로더 + AI 자막 생성 + Premiere 플러그인을 하나로 묶은 데스크톱 앱이다.
프로그램 이름은 `app-identity.toml`에 있다 (현재 "Pistachio kirinuki").

**설계 기준은 [SPEC.md](SPEC.md).** 작업 전에 반드시 읽는다. 요구사항이 바뀌면 코드보다 SPEC.md를 먼저 고친다.
기술 스택과 그 이유는 [docs/tech-stack.md](docs/tech-stack.md).

## 사용자

- 프로그래밍 경험이 없는 완전 초보이며, 모든 개발을 Claude Code로 한다. **한국어로 대화**한다.
- 전문용어 없이 쉽게 설명한다. git·환경 설정·빌드·테스트 같은 기술 작업은 Claude가 직접 한다.
- 사용자가 직접 해야 하는 일(설치, 클릭, 화면 확인)은 순서대로 구체적으로 안내한다.

## 진행 방식 (SPEC.md 7장)

- 세션 하나에 단계 하나. 요청 형식: `SPEC.md 읽고 N단계 진행해줘`
- 순서: 개발 → **Claude 자체 테스트·수정 (Mac)** → 사용자 확인(Claude가 할 수 없는 것만) → 커밋
- 끝나면 "Claude가 확인한 것 / 고친 것 / 사용자가 직접 확인할 것"으로 보고한다.
- 단계를 마치면 아래 "진행 현황"을 고친다.

## 진행 현황

| 단계 | 상태 | 날짜 | 메모 |
|---|---|---|---|
| 0 | 완료 | 2026-12-07 | 폴더 구조, 이름 설정 파일, 내부 ID, 기술 스택, MIT 라이선스 |
| 1 | 완료 | 2026-12-07 | UXP 시험판. 연결은 `localhost`만 됨, 자막 올리기는 반자동(원본 모니터 [덮어쓰기] 한 번), 겹침은 먼저 시작한 클립 우선 — SPEC 2장·4.3에 기록 |
| 2 | 완료 | 2026-12-08 | 명령줄 `clipcaption-engine transcribe` → SRT (테스트 영상 8분 16초 → large-v3 float32, Mac CPU 약 2분 35초). 자막 시간: 말소리 찾기 → Whisper가 문장 시간 표시 → 문장 안에서만 단어 정렬 (WhisperX 기본 방식은 수 초~10초 넘게 어긋나서 바꿈, SPEC 3장). 짧은 자막 최소 1초. 짧은 외침 빠짐은 5단계로. GitHub 자동 테스트는 Windows만(Mac은 이 Mac에서). 미리보기는 번호 붙인 SRT만. 자막 AI는 Whisper+WhisperX 하나·모델 고르기 없음·설치 때 자동 설치로 결정(Qwen3-ASR 비교 후 제외). Mac 가속 방식은 4단계. 남은 것: GitHub 사용자 이름 변경 여부 |
| 3-1 | 완료 | 2026-12-09 | 자막 옵션 ① 전부 (기본값·동작은 SPEC 4.1 "3-1단계에서 정한 기본값과 동작"). `rebuild`로 AI 없이 옵션만 바꿔 다시 만들기, 테스트 영상 인식 결과는 `build/stt-test/게임 방송.transcript.json`(3-2단계에서 재사용). Premiere용 `--premiere`(첫 키프레임만큼 당김) 추가. 사용자 확인으로 고친 것: 1초도 못 보여 줄 짧은 문장은 다음 문장과 합침(기본 151→132개), 숏폼은 N단어 이하 또는 N×4자 이하(2단어 222→173개), 여분은 최소 표시 시간 뒤에 더하고 앞 여분이 먼저. 최신 미리보기(Premiere용): `test-media/게임 방송 (9).srt`(기본), `(10)`(숏폼 2단어), `(11)`(부호 빼기·앞 0.2/뒤 0.3초 여분·이어 붙이기·60fps). "헉!"·"아 그래?" 시간 틀림, "어 맞네" 0.15초 이른 시작은 인식 문제라 5단계 (SPEC 3장) |
| 3-2 | 완료 | 2026-12-09 | 자막 옵션 ② 전부 (SPEC 4.1 "3-2단계에서 정한 기본값과 동작"). 텍스트 정리 6가지(기본 모두 꺼짐 — 2단계 결과와 같음), 고급 옵션 2가지(음성 감지 민감도·인식 힌트, 기본 = 지금까지 값), 기본 프리셋 4개(대본 있음은 6단계) + 내 프리셋 저장·불러오기(`presets.json`), 목록(`text-lists.json`, 기본값과 다른 것만 저장). 사용자 확인으로 고친 것: 정확도/속도 옵션 통째로 없앰(늘 가장 정확한 설정, '빠르게'·'균형' 없음), 게임 방송 프리셋의 앞 여분(0.2초) 뺌. 최종 검토로 고친 것: 낱말을 뺄 때 문장 끝 부호는 앞 낱말로 옮김("알았어 음. 가자." → "알았어. 가자."), 띄어 쓴 "3 개" → "세 개". 미리보기(Premiere용 60fps): `test-media/게임 방송 (15) 게임 방송 앞 여분 없음.srt`(최신 게임 방송 프리셋), `(13) 텍스트 정리`(추임새·반복어·비속어 가리기·숫자 한글), `(14) 숏폼 프리셋`. 인식 힌트는 적은 낱말을 지어낼 수 있음 (SPEC 4.1) |
| 4 | 완료 | 2026-12-09 | 실행 방식 자동 선택 `engine/accel.py` (SPEC 3장 표): Mac = 받아 적기·말소리 찾기 Mac 그래픽카드(float32 — 테스트 영상에서 CPU와 SRT까지 완전히 같음, 2분 4초 → 1분 19초), 단어 정렬 CPU. Windows NVIDIA = CUDA float16 (설치 때 `cuda` 부품 묶음, 13단계에서 확인), AMD·Intel·그래픽카드 없음 = CPU (whisper.cpp는 글자 10.7% 달라 제외, mlx-whisper는 후보 하나만 봐서 제외). 그래픽카드 실패 시 그 단계만 CPU로 다시. 영어 번역 `--translate` (문장 단위 시간, 원래 말이 영어면 단어 정렬, 프리셋에 안 넣음, 한국어 인식 힌트를 줘도 영어로 나옴). 최종 검토로 고친 것: 모델 받기를 그래픽카드 단계 앞에 따로 함 (인터넷 문제를 그래픽카드 문제로 안내하던 것) |
| 5 | 완료 | 2026-12-09 | 화자 구분 `--speakers` (Hugging Face 토큰 → Mac 키체인, Claude는 토큰을 보지 않음 — osascript 입력 창. 모델 받은 뒤엔 토큰 없이도 됨, Mac 그래픽카드 3분 50초 → 36초·결과 같음, 1초 안쪽 화자 바뀜은 다듬음) + 화자 옵션(표시·새 자막·대시, 파일마다 빼기·이름 — 프리셋에 안 넣음, 인터뷰·대화 프리셋은 화자 구분·대시 켬). **게임 방송에서는 화자 구분이 방송인 목소리를 여러 화자로 나눔(사용자 확인) → 게임 방송 프리셋은 끔.** 게임 소리: 말소리 확률로 효과음 자리 글 빼기, 지어낸 말 목록, 빠진 말 다시 듣기(조각마다 따로 — 이어 붙이면 같은 말 되풀이라 안 씀, 8초 넘는 조각은 나눔). 후보 거르기: 다른 언어·번역해 적은 게임 대사(5음절 이상은 소리 언어를 따로 물어 0.5 미만), Whisper 확신 -1 미만, 말소리 확률 0.5 미만, 받아 적은 문장과 겹침, 같은 말. 시간 틀린 문장은 같은 말소리 구간의 같은 글 후보로 바꿈. "아 그래?" 10초 일찍 → 고침(0.3초 늦음 남음). 사용자 확인으로 없는 말 7개 거름. 2차 확인: 새로 넣은 말 12개 중 방송인 7·게임 캐릭터 3·없는 말 2. 3차 확인(17곳): 캐릭터 목소리는 구분 못 함 — 스테레오 좌우 차이는 방송인·캐릭터 값이 섞여 안 씀 (SPEC 3장). 말소리 구간 밖 문장은 2초 안 같은 말 후보로 바꿈("안녕!" 1.2초 일찍 → 고침). 남은 것: 3:26 자막 끝 이름, 게임 캐릭터 짧은 대사, "헉!" 0.12초, "와우와우와우" 0.4초 늦음 (SPEC 3장). 처리 시간 1분 19초 → 약 5분 10초, 화자 구분 켜면 5분 50초 (정확도 우선). 최종 검토로 고친 것: 인식 힌트를 다시 듣기에 안 씀(짧은 조각에 힌트 문장을 그대로 적어 냄), '2초 안 같은 말'은 후보 근처 낱말끼리만 비교, 화자 못 찾은 단어는 문장의 화자로. 미리보기: `test-media/게임 방송 (21) 최종 검토.srt` (최신), `(20)`, `(19)`, `(18) 화자 표시.srt` |

## 폴더 구조

```
app-identity.toml   이름·내부 ID·엔진 포트 — 이 파일 한 곳에서만 정의
SPEC.md             설계서 (기준)
src/clipcaption/    앱 파이썬 코드 (clipcaption = 이름과 무관한 내부 코드명)
  identity.py         app-identity.toml 읽기 → get_identity()
  common/             공통: 저장 폴더(paths), 설정 파일 읽기·저장(storage), 비밀 정보 보안 저장소(secrets), 설치 목록·저장공간·업데이트 (8·9단계)
  engine/             STT 엔진: 후처리, 내보내기, 로컬 서버 (2~8단계)
    cli.py              명령줄 실행 (clipcaption-engine)
    transcribe.py       흐름: ffmpeg 소리 뽑기 → AI 작업 프로세스 → 인식 결과
    audio.py            ffmpeg 찾기·소리 뽑기
    envs.py             자막 AI 가상환경 만들기·확인 (uv, 부품 묶음 cpu/cuda)
    accel.py            가속 방법 감지(nvidia-smi·PowerShell·sysctl) → 실행 방식 고르기 (4단계)
    env_definitions/    자막 AI 설치 목록 (pyproject.toml + uv.lock, 버전 고정)
    workers/            엔진 환경에서 실행되는 AI 작업 프로세스 (앱 코드를 불러오지 않음. 장치별 실행·그래픽카드 실패 시 CPU로)
    transcript.py       인식 결과 (엔진 공통 모양, JSON 저장·불러오기 — 형식 2: 말소리 확률·다시 듣기 후보·화자 구분 결과)
    speechcheck.py      받아 적은 말 고르기: 말소리 없는 곳·지어낸 말·다른 언어 빼기, 다시 들은 말 넣기·바꾸기 (5단계)
    speakers.py         화자: 단어에 화자 붙이기, 화자 번호·이름·빼기, 화자 목록 (5단계)
    hf_token.py         화자 구분용 Hugging Face 토큰 저장·확인 (5단계)
    languages.py        자막 언어 목록 (Whisper 100개, 단어 시간 정밀 여부)
    options.py          자막 옵션·고급 옵션 — 기본값·허용 범위·화면 이름은 여기 한 곳 (3-1·3-2단계)
    presets.py          프리셋: 기본 4개 + 내 프리셋 저장·불러오기 (설정 폴더 presets.json)
    cues.py             인식 결과 → 자막 블록 (나누기 흐름)
    textclean.py        텍스트 정리 (소리 태그, 추임새, 반복어, 숫자, 찾아 바꾸기, 비속어 — 시간 유지)
    textlists.py        추임새·비속어·찾아 바꾸기 목록 (기본값 + 사용자 편집, 설정 폴더 text-lists.json)
    numbers_ko.py       한국어 숫자 표기 ("삼십 분" ↔ "30분")
    punctuation.py      문장부호 빼기, 문장 끝 알아보기
    linebreak.py        자연스러운 줄바꿈 (끊을 자리 점수, 나누기)
    timing.py           시간 정리 (여분, 표시 시간, 읽기 속도, 이어 붙이기, 프레임, 최소 간격)
    export/             자막 파일 내보내기 (2단계 SRT, 7단계 나머지)
  gui/                앱 화면 PySide6 (9단계)
  downloader/         다운로더 (10단계)
premiere-plugin/    Premiere UXP 플러그인 (1단계 시험판, 11단계 본체) — 개발 방법은 premiere-plugin/README.md
scripts/            개발 도구: 플러그인 빌드, 1단계 테스트 서버, [앱 실행] 시험용 실행기
build/              빌드 결과·시험 기록 (자동 생성, git에 올리지 않음)
installer/          설치 프로그램 Win/Mac (12단계)
tests/              자동 테스트 (pytest)
docs/               기술 스택, Premiere 업데이트 체크리스트 등
.github/workflows/  GitHub 자동 테스트 (Windows. Mac은 Claude가 이 Mac에서 직접)
test-media/         사용자 테스트 영상 — git에 올리지 않음
```

새 폴더가 필요하면 만들고 이 목록을 고친다 (예: 빌드 도구는 `scripts/`).

## 명령어

- 자동 테스트 전체: `uv run pytest`
- 플러그인 빌드: `uv run python scripts/build_premiere_plugin.py` (UXP Developer Tools에서 `build/premiere-plugin/manifest.json`을 Load & Watch)
- 1단계 테스트 서버: `uv run python scripts/uxp_test_server.py` (진짜 엔진은 8단계)
- 자막 엔진 (명령줄, 2단계): `uv run clipcaption-engine status` / `install whisperx` / `languages` / `transcribe <영상> [--language ko --start 1:30 --end 2:00 -o 저장.srt --json 결과.json] [자막 옵션]`
  - 실행 방식 (4단계): `status`가 이 컴퓨터와 실행 방식을 보여 준다. `install whisperx`는 컴퓨터에 맞는 부품만 받는다 (Windows NVIDIA만 `cuda`). 시험용으로 `transcribe --device cpu|mps|cuda` (기본 auto). 이 Mac은 Mac 그래픽카드로 돈다.
  - 영어 번역 (4단계): `transcribe <영상> --language ko --translate` → 영어 자막 (문장 단위 시간). `--json`으로 저장하면 `rebuild`도 된다.
  - 자막 옵션만 바꿔 다시 만들기 (AI 다시 안 돌림, 몇 초): `rebuild 결과.json [-o 저장.srt] [--preset 이름] [자막 옵션]`. 옵션 목록은 `rebuild --help` (예: `--shortform 2`, `--remove-punctuation .,`, `--fps 60 --lead-in 200 --chain`, `--fillers --repeats --profanity mask --numbers hangul`). 프리셋 위에 준 옵션이 덮어쓴다 (끄기: `--no-chain`, `--shortform 0`, `--fps off`).
  - 고급 옵션 (transcribe만): `--sensitivity low|normal|high`, `--hint "문장"`. 정확도/속도 옵션은 없다 (늘 가장 정확한 설정 — 사용자 결정).
  - 화자 구분 (5단계): `transcribe … --speakers` (Hugging Face 토큰 필요 — 모델을 받은 뒤에는 없어도 됨). 화자 옵션 `--speaker-labels off|prefix`, `--no-speaker-split`, `--dash`. 파일마다: `--exclude-speaker 2`, `--speaker-name 1=철수` (transcribe·rebuild, 프리셋에 안 넣음). 받아 적은 뒤 화자 목록(말한 시간·처음 몇 마디)을 보여 준다.
  - 토큰: `token` (상태) / `token set` (표준 입력 또는 숨김 입력 — **Claude는 토큰을 직접 다루지 않는다**: 사용자가 macOS 입력 창에 붙여 넣게 하고 `osascript … | clipcaption-engine token set`으로 넘김, 토큰을 화면·로그에 찍지 않음) / `token check` / `token delete`. 저장 위치는 OS 보안 저장소(서비스 이름 `keyring_service`). 자동 테스트는 메모리 저장소로 바꿔서 돈다 (`tests/conftest.py` `memory_secrets`).
  - 빠진 말 다시 듣기·게임 소리 거르기 (5단계)는 늘 켜짐. 시험용으로만 `transcribe --no-relisten`.
  - 프리셋 (3-2단계): `presets` / `preset show 게임 방송` / `preset save 이름 [--from 프리셋] [옵션]` / `preset delete 이름`.
  - 텍스트 정리 목록: `lists` (보기) / `lists replace --add 유튭 유튜브` (`--remove`, `--move 찾을말 1`, `--import 파일`, `--export 파일`, `--reset`) / `lists fillers ko --add 막` / `lists profanity --add …` / `lists profanity-exceptions --add …`.
  - 프리셋·목록 파일은 설정 폴더(Mac은 저장 폴더와 같음). 자동 테스트는 이 파일들을 임시 폴더로 바꿔서 돈다 (`tests/conftest.py` `isolated_settings`).
  - 사용자에게 보여 줄 미리보기는 영상 옆에 `게임 방송 (번호) 짧은 설명.srt`로 (예: `게임 방송 (12) 숏폼 개선.srt`, SPEC 7장). 번호는 계속 늘리고 예전 파일 이름은 바꾸지 않는다. `-o`로 이름을 직접 준다.
  - **Premiere용 `--premiere`**: 영상이 키프레임으로 시작하지 않으면 Premiere가 앞부분을 잘라 내므로 자막을 그만큼 당긴다 (SPEC 4.3, 테스트 영상 1.183초). 사용자는 Premiere(`test-media/test timeline.prproj`, 60fps 시퀀스)에서 확인하므로 미리보기는 `--premiere`로 만든다. 프레임 맞춤(`--fps`)은 시퀀스와 같은 값(테스트 영상 60).
  - 엔진 환경·모델·캐시는 저장 폴더(Mac `~/Library/Application Support/clipcaption`)에 생긴다. 테스트 때 위치를 바꾸려면 환경 변수 `CLIPCAPTION_DATA_DIR`.
  - 진짜 WhisperX 자동 시험(`tests/test_engine_whisperx_real.py`)은 엔진 환경과 모델이 이미 받아져 있을 때만 돈다 (GitHub 자동 테스트에서는 건너뜀).
- uv 위치: `~/.local/bin/uv` (Python 3.12는 uv가 받아서 관리. 시스템 Python 3.14는 쓰지 않는다)
- 패키지 추가: `uv add <이름>` (개발용은 `uv add --dev <이름>`) — `uv.lock`도 함께 커밋

## 꼭 지킬 규칙

1. **이름은 `app-identity.toml`에만.** 코드에서는 `get_identity().app_name`을 쓴다. 플러그인 manifest·설치 스크립트도 빌드 때 이 파일에서 값을 가져온다. 코드 폴더에 이름을 직접 적으면 테스트가 실패한다 (`tests/test_repo_rules.py`).
2. **내부 ID(`[ids]`, `[engine]`)는 첫 공개 배포 후 절대 바꾸지 않는다.** 바꾸면 기존 사용자에게 다른 프로그램으로 인식된다.
3. **화면에 보이는 기능 이름은 `다운로더` / `자막 생성` / `Premiere 플러그인`.** "STT GUI", "STT 엔진", "모듈"은 개발용 용어라 화면에 쓰지 않는다.
4. **Windows·Mac을 같은 코드로 함께 만든다.** 경로는 `pathlib`, OS별로 다른 부분(경로, 그래픽카드 가속, 보안 저장소, 설치)은 처음부터 Windows 코드도 쓴다. 사용자 직접 테스트는 Mac만, Windows는 13단계에서 한 번에.
5. **비밀 정보 금지.** 토큰·쿠키·개인 폴더 경로·이메일을 코드·로그·커밋에 넣지 않는다. 비밀은 `keyring`(OS 보안 저장소)에 `keyring_service` 이름으로 저장. 커밋 전에 변경 내용을 훑어본다.
6. **`test-media/`는 절대 커밋하지 않는다** (`.gitignore`에 등록됨).
7. **외부 전송 없음.** 사용 기록·통계·오류를 밖으로 보내지 않는다. 인터넷은 SPEC.md 2장 용도에만.
8. **테스트:** 기능마다 자동 테스트를 함께 만든다. 이전 단계 테스트까지 전부 통과해야 단계 완료. AI 정확도·속도 비교 같은 성능 테스트는 하지 않는다.
9. **자막 AI는 Whisper + WhisperX 한 가지, 앱과 별도 가상환경.** 모델은 정확도 우선으로 Whisper large-v3 하나. 자막 AI·모델을 고르는 화면은 없고, 설치할 때 가속 방법을 감지해 자동으로 받는다 (SPEC.md 3장·5장). Qwen3-ASR은 검토 후 넣지 않기로 함. 앱 자체 환경에 torch 같은 AI 라이브러리를 넣지 않는다.
   AI 라이브러리를 새로 넣거나 버전을 올리면 **스스로 통계를 보내는 기능이 있는지 확인하고 끈다** (예: pyannote — SPEC.md 11장).
10. 자막 생성 소개 문구는 확인된 사실만 쓰고 "가장 정확" 같은 비교 표현을 쓰지 않는다 (SPEC.md 3장).

## git

- 기본 브랜치 `main`. GitHub 공개 저장소 `Pistachio-edit/pistachio-kirinuki` 에 연결 (2단계). 올리면 GitHub Actions 가 Windows 에서 자동 테스트를 돌린다 (Mac 은 올리기 전에 Claude 가 이 Mac 에서 `uv run pytest`) (`.github/workflows/tests.yml`). 결과 확인: `gh run list`.
- GitHub 도구 `gh` 는 `~/.local/bin/gh` (로그인됨).
- 커밋 작성자는 GitHub noreply 이메일(`365596958+Pistachio-edit@users.noreply.github.com`, 이 저장소 설정에만 지정). 사용자 개인 이메일을 커밋·코드·문서에 절대 넣지 않는다.
- 공개 저장소이므로 올리기 전에 변경 내용에 비밀 정보·개인 경로가 없는지 꼭 훑어본다.
