# Premiere 플러그인 (UXP)

Premiere Pro 안에서 선택한 클립의 자막을 만들어 타임라인에 올리는 패널. SPEC.md 4.3.

- 1단계: 검증용 시험판 (선택 클립 읽기, 테스트 자막 올리기, 로컬 서버 연결, 앱 실행 버튼) ← 지금
- 11단계: 본체 (엔진 API 연동)

## 규칙

- 패널에 보이는 이름과 플러그인 ID는 `manifest.json`에 직접 적지 않는다.
  빌드할 때 저장소 최상위의 `app-identity.toml`에서 가져와 넣는다
  (`display.app_name`, `ids.uxp_plugin_id`, 앱 열기 주소 `ids.url_scheme`, 엔진 포트 `engine.ports`).
  소스에는 `manifest.template.json`만 있고, 값이 들어갈 자리는 `__FROM_APP_IDENTITY__`로 적는다.
- 플러그인 코드에서 이름·ID·포트가 필요하면 빌드가 만든 `identity.js`를 쓴다.
- 앱(엔진)에는 `localhost:포트`로 접속한다. Premiere UXP는 `127.0.0.1` 주소를 막는다 (1단계 확인).
- 실제 자막 기능은 모두 STT 엔진에 요청만 보낸다. 플러그인 안에서 직접 만들지 않는다.

## 폴더

```
manifest.template.json   manifest 틀 (이름·ID·주소는 빌드 때 채움)
src/
  index.html, styles.css, main.js   패널 화면
  lib/srt.js         SRT 글자 만들기 (Premiere의 SRT 처리 특성에 맞춤)
  lib/clips.js       선택 클립 정리·겹침 처리·자막 위치 확인 (Premiere와 무관한 계산 → 자동 테스트 대상)
  lib/premiere.js    Premiere UXP API 호출 모음
  lib/captions.js    테스트 자막 준비 → [덮어쓰기] 기다리기 → 확인
  lib/connection.js  앱(엔진)과 HTTP/WebSocket 연결
  lib/launcher.js    [앱 실행] 버튼 (앱 열기 주소)
  lib/selftest.js    자동 점검
  lib/korean.js      한국어 조사(이/가, 을/를)
```

## 개발할 때 (Mac)

1. 빌드: `uv run python scripts/build_premiere_plugin.py` → `build/premiere-plugin/`
2. Premiere: 설정 → 플러그인 → **개발자 모드 활성화** 켜고 Premiere 다시 시작 (한 번만)
3. UXP Developer Tools → Add Plugin → `build/premiere-plugin/manifest.json` → **Load & Watch**
   (다시 빌드하면 패널이 자동으로 새로 고침된다. `manifest.template.json`을 바꿨을 때만 Unload 후 다시 Load)
4. 패널 열기: Premiere 메뉴 창 → UXP 플러그인 → 앱 이름
5. 테스트 서버: `uv run python scripts/uxp_test_server.py` (진짜 엔진은 8단계)
6. [앱 실행] 버튼 시험: `uv run python scripts/make_test_launcher.py` — 앱 열기 주소로 테스트 서버를 켜는
   작은 시험용 실행기를 만들어 Mac에 등록한다. 다 쓰면 `--remove`로 지운다.

### Claude가 Premiere 화면을 누르지 않고 시험하기 (개발용)

테스트 서버에 명령을 보내면 연결된 패널이 실행하고 결과를 `build/uxp-test/reports/latest.json`에 남긴다.

```bash
curl -s -X POST localhost:47610/dev/command -H 'Content-Type: application/json' -d '{"cmd":"selftest"}'
```

명령: `probe`(연결 시험) `read`(선택 클립 읽기) `captions`(테스트 자막) `selftest`(자동 점검)
`progress`(진행률 받기) `tracks`(자막 트랙·시작/끝 표시 읽기) `ui`(패널에 보이는 글자) `cancel-wait`(기다리기 그만).
패널 기록은 `build/uxp-test/plugin-log.jsonl`에 쌓인다.

## 1단계에서 확인한 Premiere 동작 (27.0)

- 자막(SRT) 항목은 UXP의 덮어쓰기·삽입 명령으로 타임라인에 올라가지 않는다 (성공이라고 답하지만 아무 일 없음).
  → 원본 모니터에 열고 재생 위치를 맞춰 두면 사용자가 **[덮어쓰기]를 한 번** 눌러 올린다.
- SRT의 첫 자막 앞 빈 시간은 없어지고, 자막 시간은 프레임 단위로 내림된다 → `srt.js`의 `makeTimelineSrt()`가 맞춘다.
- 타임라인 시작(In)·끝(Out) 표시가 없을 때 `getInPoint()`/`getOutPoint()`는 음수(-400000초)를 돌려준다.
- 선택한 영상 클립과 연결된 소리 클립은 따로 선택 항목으로 나온다 → `clips.js`의 `mergeLinkedItems()`가 묶는다.
- 속도 100%는 `1`로 나온다.
