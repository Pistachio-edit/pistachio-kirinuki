// [앱 실행] 버튼 — 앱 열기 주소(예: clipcaption://start)로 앱을 연다.
// manifest.json 의 requiredPermissions.launchProcess.schemes 에 주소 형식이 들어 있어야 한다.
// 처음 누를 때 Premiere가 "열어도 될까요?" 확인 창을 띄운다 (사용자가 직접 허용).
"use strict";

const identity = require("../identity.js");

function launchUrl(action) {
  return `${identity.urlScheme}://${action || "start"}`;
}

async function launchApp() {
  const { shell } = require("uxp");
  const url = launchUrl("start");
  try {
    const result = await shell.openExternal(url, `${identity.appName} 앱을 실행합니다 (자막 생성 기능 사용).`);
    return result === "" || result === undefined ? { ok: true, url } : { ok: false, url, error: String(result) };
  } catch (e) {
    return { ok: false, url, error: e && e.message ? e.message : String(e) };
  }
}

module.exports = { launchUrl, launchApp };
