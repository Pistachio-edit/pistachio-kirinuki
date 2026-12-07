# Premiere 플러그인 (UXP)

Premiere Pro 안에서 선택한 클립의 자막을 만들어 타임라인에 올리는 패널. SPEC.md 4.3.

- 1단계: 검증용 시험판 (선택 클립 읽기, 테스트 자막 올리기, 로컬 서버 연결, 앱 실행 버튼)
- 11단계: 본체 (엔진 API 연동)

## 규칙

- 패널에 보이는 이름과 플러그인 ID는 `manifest.json`에 직접 적지 않는다.
  빌드할 때 저장소 최상위의 `app-identity.toml`에서 가져와 넣는다
  (`display.app_name`, `ids.uxp_plugin_id`, 엔진 포트는 `engine.ports`).
- 실제 자막 기능은 모두 STT 엔진에 요청만 보낸다. 플러그인 안에서 직접 만들지 않는다.
