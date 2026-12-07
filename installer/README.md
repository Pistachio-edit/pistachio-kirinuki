# 설치 프로그램

12단계에서 만든다. SPEC.md 5장.

- 기능 선택: 다운로더 / 자막 생성 / Premiere 플러그인(자막 생성 필요) — 최소 하나 선택
- Windows: Inno Setup (`AppId`는 `app-identity.toml`의 `ids.windows_installer_guid`)
- Mac: 12단계에서 방식 확정 (번들 ID는 `ids.macos_bundle_id`)
- 설치 폴더 이름·창 제목 등 보이는 이름은 `display.app_name`에서 가져온다.
