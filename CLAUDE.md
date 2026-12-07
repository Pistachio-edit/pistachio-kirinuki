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
| 1 | 완료 (사용자 확인 대기) | 2026-12-07 | UXP 시험판. 연결은 `localhost`만 됨, 자막 올리기는 반자동(원본 모니터 [덮어쓰기] 한 번), 겹침은 먼저 시작한 클립 우선 — SPEC 2장·4.3에 기록 |
| 2 | 다음 차례 | | 엔진 기본: 오디오 → WhisperX → SRT. 시작 전 GitHub 연결·커밋 작성자 이메일 교체 |

## 폴더 구조

```
app-identity.toml   이름·내부 ID·엔진 포트 — 이 파일 한 곳에서만 정의
SPEC.md             설계서 (기준)
src/clipcaption/    앱 파이썬 코드 (clipcaption = 이름과 무관한 내부 코드명)
  identity.py         app-identity.toml 읽기 → get_identity()
  common/             공통: 설정, 저장 폴더, 설치 목록, 저장공간, 업데이트 (8·9단계)
  engine/             STT 엔진: 후처리, 내보내기, 로컬 서버 (2~8단계)
  gui/                앱 화면 PySide6 (9단계)
  downloader/         다운로더 (10단계)
premiere-plugin/    Premiere UXP 플러그인 (1단계 시험판, 11단계 본체) — 개발 방법은 premiere-plugin/README.md
scripts/            개발 도구: 플러그인 빌드, 1단계 테스트 서버, [앱 실행] 시험용 실행기
build/              빌드 결과·시험 기록 (자동 생성, git에 올리지 않음)
installer/          설치 프로그램 Win/Mac (12단계)
tests/              자동 테스트 (pytest)
docs/               기술 스택, Premiere 업데이트 체크리스트 등
test-media/         사용자 테스트 영상 — git에 올리지 않음
```

새 폴더가 필요하면 만들고 이 목록을 고친다 (예: 빌드 도구는 `scripts/`).

## 명령어

- 자동 테스트 전체: `uv run pytest`
- 플러그인 빌드: `uv run python scripts/build_premiere_plugin.py` (UXP Developer Tools에서 `build/premiere-plugin/manifest.json`을 Load & Watch)
- 1단계 테스트 서버: `uv run python scripts/uxp_test_server.py` (진짜 엔진은 8단계)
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
9. **AI 엔진(Whisper / WhisperX / Qwen3-ASR)은 엔진마다 별도 가상환경.** 앱 자체 환경에 torch 같은 AI 라이브러리를 넣지 않는다.
10. 엔진 소개 문구에 추천 표시나 "가장 정확" 같은 비교 표현을 쓰지 않는다 (SPEC.md 3장).

## git

- 기본 브랜치 `main`. 아직 GitHub에 연결하지 않았다 (2단계에서 연결).
- 커밋 작성자는 이 저장소 전용 임시값(`noreply@clipcaption.invalid`)이다. 사용자 개인 이메일을 커밋에 넣지 않는다.
  2단계에서 GitHub에 처음 올리기 전에, 사용자의 GitHub noreply 이메일(`…@users.noreply.github.com`)로 바꾸고 그동안의 커밋 작성자도 함께 고친다.
