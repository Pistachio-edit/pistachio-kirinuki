// Premiere 패널 화면 — 1단계 검증 시험판.
"use strict";

const uxp = require("uxp");
const identity = require("./identity.js");
const korean = require("./lib/korean.js");
const connection = require("./lib/connection.js");
const launcher = require("./lib/launcher.js");
const premiere = require("./lib/premiere.js");
const { analyzeSelection, formatTime } = require("./lib/clips.js");
const { prepareTestCaptions, waitForPlacedCaptions } = require("./lib/captions.js");
const { runSelfTest } = require("./lib/selftest.js");

const RECONNECT_MS = 5000;
const MAX_LOG_LINES = 300;

let link = null; // 앱과의 WebSocket 연결 (connection.EngineLink)
let busy = false;
let reconnectTimer = null;
let progressWaiter = null;
let waitCancelled = false; // [기다리기 그만] 버튼

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function now() {
  const d = new Date();
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map((v) => String(v).padStart(2, "0")).join(":");
}

function log(message, level) {
  const box = $("log");
  box.appendChild(el("div", `log-line ${level || "info"}`, `${now()}  ${message}`));
  while (box.childNodes.length > MAX_LOG_LINES) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
  (level === "error" ? console.error : console.log)(message);
  if (link && link.isOpen) {
    try {
      link.send({ type: "log", level: level || "info", message });
    } catch (e) {
      // 기록 전송 실패는 무시
    }
  }
}

function setStatus(text, kind) {
  const box = $("engine-status");
  box.textContent = text;
  box.className = `status ${kind || ""}`;
  $("btn-launch").classList.toggle("hidden", kind === "good");
}

function setProgress(percent, text) {
  const wrap = $("progress");
  if (percent === null) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  $("progress-bar").style.width = `${Math.max(0, Math.min(100, percent))}%`;
  $("progress-text").textContent = text || `${Math.round(percent)}%`;
}

function card(parent, title, lines, kind) {
  const box = el("div", `card ${kind || ""}`);
  box.appendChild(el("div", "card-title", title));
  for (const line of lines) box.appendChild(el("div", "card-line", line));
  parent.appendChild(box);
  return box;
}

/** 버튼 작업을 하나씩만 실행하고, 오류는 화면에 보여 준다 */
function guard(name, fn) {
  return async () => {
    if (busy) {
      log("다른 작업이 진행 중입니다. 끝난 뒤 다시 눌러 주세요.", "warn");
      return null;
    }
    busy = true;
    document.body.classList.add("busy");
    try {
      return await fn();
    } catch (e) {
      const text = premiere.errorText(e);
      log(`${name}: ${text}`, "error");
      return { error: text };
    } finally {
      busy = false;
      document.body.classList.remove("busy");
    }
  };
}

// ── ① 앱 연결 ────────────────────────────────────────────────

async function connect(quiet) {
  if (!quiet) setStatus("앱을 찾는 중…", "pending");
  const found = await connection.findEngine(800);
  if (!found.found) {
    link = null;
    setStatus(`${korean.subject(identity.appName)} 실행 중이 아닙니다.`, "bad");
    if (!quiet) log("앱을 찾지 못했습니다 (후보 주소를 모두 확인함).", "warn");
    scheduleReconnect();
    return false;
  }
  try {
    const newLink = new connection.EngineLink(found.host, found.port, onEngineMessage, onEngineClosed);
    await newLink.open(3000);
    link = newLink;
    setStatus(`연결됨 — ${found.host}:${found.port}`, "good");
    log(`앱과 연결됨: ${found.host}:${found.port} (HTTP + WebSocket)`);
    link.send({
      type: "hello",
      plugin: { id: identity.pluginId, premiere: uxp.host && uxp.host.version, uxp: uxp.versions && uxp.versions.uxp },
    });
    return true;
  } catch (e) {
    link = null;
    setStatus(`앱은 찾았지만 실시간 연결(WebSocket)에 실패했습니다: ${premiere.errorText(e)}`, "warn");
    scheduleReconnect();
    return false;
  }
}

function scheduleReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(async () => {
    reconnectTimer = null;
    if (!link && !busy) await connect(true);
    else if (!link) scheduleReconnect();
  }, RECONNECT_MS);
}

function onEngineClosed() {
  link = null;
  setStatus(`${identity.appName}와의 연결이 끊어졌습니다. 다시 찾는 중…`, "bad");
  log("앱과의 연결이 끊어졌습니다.", "warn");
  scheduleReconnect();
}

function onEngineMessage(message) {
  if (message.type === "progress") {
    setProgress(message.percent, message.text);
  } else if (message.type === "progress-done") {
    setProgress(100, message.text || "완료");
    if (progressWaiter) progressWaiter(message);
  } else if (message.type === "command") {
    runRemoteCommand(message);
  }
}

const findAction = guard("앱 찾기", () => connect(false));

const launchAction = guard("앱 실행", async () => {
  log(`${identity.appName} 실행을 요청합니다 (${launcher.launchUrl("start")})`);
  const result = await launcher.launchApp();
  if (!result.ok) {
    log(`앱을 실행하지 못했습니다: ${result.error}`, "error");
    setStatus(`앱을 실행하지 못했습니다: ${result.error}`, "bad");
    return result;
  }
  setStatus("앱이 켜지기를 기다리는 중…", "pending");
  for (let i = 0; i < 30; i += 1) {
    await new Promise((r) => setTimeout(r, 1000));
    if (await connect(true)) {
      log(`앱 실행 후 ${i + 1}초 만에 연결됨`);
      return { ok: true, seconds: i + 1 };
    }
  }
  log("앱을 실행했지만 30초 안에 연결되지 않았습니다.", "error");
  return { ok: false, error: "연결 시간 초과" };
});

const connectionTestAction = guard("연결 방식 시험", async () => {
  const box = $("conn-results");
  clear(box);
  box.appendChild(el("div", "muted", "확인 중…"));
  const rows = await connection.runConnectionTest();
  clear(box);
  for (const row of rows) {
    const r = row.result;
    const text = r.ok ? `됨 (${r.ms}ms)` : `안 됨 — ${r.error}`;
    box.appendChild(el("div", `result-line ${r.ok ? "good" : "bad"}`, `${r.ok ? "✔" : "✖"} ${row.kind}  ${row.host}:${row.port}  ${text}`));
  }
  const hello = rows.find((row) => row.result.ok && row.result.body);
  if (hello && hello.result.body.received) {
    const h = hello.result.body.received;
    box.appendChild(el("div", "muted", `앱이 받은 요청 정보 — Origin: ${h.origin || "(없음)"} / User-Agent: ${h.user_agent || "(없음)"}`));
  }
  log(`연결 방식 시험: ${rows.map((row) => `${row.kind} ${row.host} ${row.result.ok ? "됨" : "안 됨"}`).join(", ")}`);
  return rows.map((row) => ({ host: row.host, port: row.port, kind: row.kind, ok: row.result.ok, ms: row.result.ms, error: row.result.error, received: row.result.body && row.result.body.received }));
});

const progressTestAction = guard("진행률 받기 시험", async () => {
  if (!link || !link.isOpen) throw new premiere.UserError("앱과 연결되어 있지 않습니다.");
  setProgress(0, "시작…");
  const done = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("진행률 메시지를 10초 안에 다 받지 못했습니다")), 10000);
    progressWaiter = (message) => {
      clearTimeout(timer);
      resolve(message);
    };
  });
  link.send({ type: "progress-test", steps: 5 });
  try {
    await done;
    log("진행률 받기 시험: 앱이 보낸 진행률을 실시간으로 받았습니다.");
    return { ok: true };
  } finally {
    progressWaiter = null;
    setTimeout(() => setProgress(null), 1500);
  }
});

// ── ② 선택한 클립 ─────────────────────────────────────────────

function renderClips(selection, analysis) {
  const box = $("clip-results");
  clear(box);
  if (analysis.clips.length === 0) {
    box.appendChild(el("div", "bad", "선택한 클립이 없습니다. 타임라인에서 클립을 선택한 뒤 다시 눌러 주세요."));
    return;
  }
  const fps = selection.frameRate ? `${Math.round(selection.frameRate * 1000) / 1000}fps` : "fps 모름";
  box.appendChild(
    el("div", "muted", `시퀀스 "${selection.sequenceName}" (${fps}) — 클립 ${analysis.clips.length}개 (자막 생성 가능 ${analysis.supportedCount}개)`)
  );
  if (analysis.overlapPairs.length > 0) {
    box.appendChild(
      el(
        "div",
        "warn",
        `시간이 겹치는 클립이 ${analysis.overlapPairs.length}쌍 있습니다. 겹치는 구간에는 먼저 시작한 클립의 자막만 올립니다. ` +
          "다른 클립의 자막이 필요하면 그 클립만 선택해 따로 실행해 주세요."
      )
    );
  }
  analysis.clips.forEach((clip, i) => {
    const lines = [
      `타임라인: ${formatTime(clip.start)} → ${formatTime(clip.end)}`,
      `원본 구간: ${formatTime(clip.inPoint)} → ${formatTime(clip.outPoint)}`,
      `파일: ${clip.mediaPath || "(없음)"}`,
      `속도: ${clip.speed === undefined ? "?" : `${Math.round(Number(clip.speed) * 100)}%`}${clip.reversed ? " (거꾸로)" : ""}`,
    ];
    if (clip.supported) {
      lines.push("✔ 자막 생성 가능");
    } else {
      for (const reason of clip.reasons) lines.push(`✖ ${reason}`);
    }
    if (clip.readErrors.length) lines.push(`읽기 오류: ${clip.readErrors.join(", ")}`);
    card(box, `${i + 1}. ${clip.name || "(이름 없음)"}  [${clip.tracks.join(" ")}]`, lines, clip.supported ? "good" : "bad");
  });
}

function summarizeClips(selection, analysis) {
  return {
    sequenceName: selection.sequenceName,
    frameRate: selection.frameRate,
    rawCount: selection.raw.length,
    overlapPairs: analysis.overlapPairs.length,
    clips: analysis.clips.map((c) => ({
      name: c.name, tracks: c.tracks, start: c.start, end: c.end, inPoint: c.inPoint, outPoint: c.outPoint,
      speed: c.speed, reversed: c.reversed, mediaPath: c.mediaPath, supported: c.supported, reasons: c.reasons,
      readErrors: c.readErrors,
    })),
  };
}

const readClipsAction = guard("선택 클립 읽기", async () => {
  const selection = await premiere.readSelectedItems();
  const analysis = analyzeSelection(selection.raw);
  renderClips(selection, analysis);
  log(`선택 클립 읽기: 타임라인 항목 ${selection.raw.length}개 → 클립 ${analysis.clips.length}개`);
  return summarizeClips(selection, analysis);
});

// ── ③ 테스트 자막 올리기 ──────────────────────────────────────

/** 사용자가 누를 버튼 안내 */
const OVERWRITE_GUIDE = [
  "👉 원본 모니터(왼쪽 위 화면) 아래쪽의 [덮어쓰기] 버튼을 한 번 눌러 주세요.",
  "    버튼 모양: 네모 위에 아래 화살표. 마우스를 올리면 \"덮어쓰기\"라고 나옵니다.",
  "    재생 위치는 플러그인이 맞춰 두었으니 움직이지 마세요.",
];

/**
 * 준비된 자막(plan)을 사용자가 [덮어쓰기]로 올릴 때까지 안내하고 기다린다.
 * 반환: captions.waitForPlacedCaptions() 결과
 */
async function waitForOverwrite(box, plan, sequence) {
  const lines = [
    `자막 ${plan.srt.count}개 (클립 ${plan.clips.length}개, 타임라인 ${formatTime(plan.srt.placeAt)} → ${formatTime(plan.srt.end)})`,
    `SRT 저장: ${plan.srt.savedBy} · 프로젝트의 "${identity.appName} 자막" 폴더로 가져옴 · 원본 모니터에 열어 둠`,
  ];
  for (const w of plan.warnings) lines.push(`⚠ ${w}`);
  lines.push(...OVERWRITE_GUIDE);
  if (plan.alreadyPlaced) lines.push("⚠ 같은 위치에 같은 시간의 자막이 이미 있어서, 덮어써도 바뀐 것을 알아채지 못할 수 있습니다.");
  const guideCard = card(box, "자막 준비 완료 — [덮어쓰기]를 눌러 주세요", lines, "warn");
  const status = el("div", "muted", "기다리는 중…");
  guideCard.appendChild(status);

  waitCancelled = false;
  $("btn-cancel-wait").classList.remove("hidden");
  try {
    return await waitForPlacedCaptions(sequence, plan, {
      isCancelled: () => waitCancelled,
      onTick: (ms) => {
        status.textContent = `기다리는 중… ${Math.round(ms / 1000)}초`;
      },
    });
  } finally {
    $("btn-cancel-wait").classList.add("hidden");
    box.removeChild(guideCard);
  }
}

function renderPlacement(box, plan, result) {
  const check = result.check || {};
  const lines = [];
  let title;
  let kind = "bad";
  if (result.ok) {
    kind = "good";
    title = "✔ 자막이 클립 위치에 맞게 올라갔습니다";
    lines.push(`자막 트랙 ${check.trackIndex + 1}에 자막 ${check.matched}개 · 위치 오차 최대 ${Math.round(check.maxDiff * 1000)}ms`);
  } else if (result.cancelled) {
    title = "기다리기를 그만두었습니다";
    lines.push("자막 파일은 프로젝트에 가져와 두었습니다. 직접 끌어다 놓아도 됩니다.");
  } else {
    title = result.changed ? "✖ 자막이 올라왔지만 위치가 맞지 않습니다" : "✖ 시간 안에 자막이 올라오지 않았습니다";
    lines.push(`제자리에 있는 자막: ${check.matched || 0}/${plan.cues.length}개`);
    if (result.changed) lines.push("재생 위치를 움직였거나, 타임라인에 시작(In)·끝(Out) 표시가 있으면 이렇게 됩니다. ⌘Z / Ctrl+Z로 되돌린 뒤 다시 해 주세요.");
  }
  plan.clips.forEach((clip, i) => {
    const mine = plan.cues.filter((c) => c.clipIndex === i);
    const range = mine.length ? `${formatTime(mine[0].start)} → ${formatTime(mine[mine.length - 1].end)}` : "없음 (다른 클립과 완전히 겹침)";
    lines.push(`${i + 1}. ${clip.name}: 자막 ${mine.length}개 (${range})`);
  });
  card(box, title, lines, kind);
}

const captionsAction = guard("테스트 자막 올리기", async () => {
  const box = $("caption-results");
  clear(box);
  const selection = await premiere.readSelectedItems();
  const analysis = analyzeSelection(selection.raw);
  renderClips(selection, analysis);
  if (analysis.supportedCount === 0) {
    box.appendChild(el("div", "bad", "자막을 만들 수 있는 클립이 선택되지 않았습니다."));
    return { ok: false, supportedCount: 0 };
  }
  const plan = await prepareTestCaptions(analysis, selection, { link, log });
  const result = await waitForOverwrite(box, plan, selection.sequence);
  renderPlacement(box, plan, result);
  log(result.ok ? `테스트 자막 ${plan.srt.count}개를 올렸습니다.` : "테스트 자막을 확인하지 못했습니다.", result.ok ? "info" : "warn");
  return {
    ok: result.ok,
    srt: plan.srt,
    cues: plan.cues,
    warnings: plan.warnings,
    wait: { ok: result.ok, cancelled: result.cancelled, timedOut: result.timedOut, changed: result.changed, waitedMs: result.waitedMs, check: result.check },
    captionTracks: result.captionTracks,
  };
});

// ── ④ 자동 점검 ───────────────────────────────────────────────

const selfTestAction = guard("자동 점검", async () => {
  const box = $("selftest-results");
  clear(box);
  const status = el("div", "muted", "시작…");
  box.appendChild(status);
  const report = await runSelfTest(
    link,
    log,
    (name) => {
      status.textContent = `${name}…`;
    },
    (plan, sequence) => waitForOverwrite(box, plan, sequence)
  );
  clear(box);
  box.appendChild(el("div", report.ok ? "good" : "bad", report.ok ? "✔ 자동 점검 통과" : `✖ 자동 점검 실패: ${report.error}`));
  for (const s of report.steps) {
    box.appendChild(el("div", `result-line ${s.ok ? "good" : "bad"}`, `${s.ok ? "✔" : "✖"} ${s.name}${s.error ? ` — ${s.error}` : ""}`));
  }
  if (report.projectPath) box.appendChild(el("div", "muted", `시험용 프로젝트: ${report.projectPath} (저장하지 않고 닫아도 됩니다)`));
  log(report.ok ? "자동 점검 통과" : `자동 점검 실패: ${report.error}`, report.ok ? "info" : "error");
  return report;
});

// ── 개발용 원격 명령 (테스트 서버 → 플러그인) ─────────────────
// Claude가 Premiere 화면을 누르지 않고도 시험을 돌릴 수 있게 한다. 테스트 서버에서만 보낸다.

const tracksAction = guard("자막 트랙 읽기", async () => {
  const { sequence } = await premiere.getActiveContext();
  return { captionTracks: await premiere.readCaptionTracks(sequence), timelineMarks: await premiere.readTimelineMarks(sequence) };
});

// 화면에 보이는 결과 글자 (Claude가 패널을 보지 않고 확인할 때). 작업 중에도 실행된다.
async function uiTextAction() {
  const text = (id) => {
    const lines = [];
    const walk = (node) => {
      for (const child of Array.from(node.childNodes)) {
        if (child.nodeType === 3) continue;
        if (child.childNodes.length === 1 && child.firstChild.nodeType === 3) lines.push(child.textContent);
        else walk(child);
      }
    };
    walk($(id));
    return lines;
  };
  return {
    busy,
    status: $("engine-status").textContent,
    cancelWaitVisible: !$("btn-cancel-wait").classList.contains("hidden"),
    clips: text("clip-results"),
    captions: text("caption-results"),
    selftest: text("selftest-results"),
  };
}

async function cancelWaitAction() {
  waitCancelled = true;
  return { cancelled: true };
}

const REMOTE_COMMANDS = {
  probe: connectionTestAction,
  read: readClipsAction,
  captions: captionsAction,
  selftest: selfTestAction,
  progress: progressTestAction,
  tracks: tracksAction,
  ui: uiTextAction,
  "cancel-wait": cancelWaitAction,
};

async function runRemoteCommand(message) {
  const action = REMOTE_COMMANDS[message.cmd];
  if (!action) {
    log(`알 수 없는 원격 명령: ${message.cmd}`, "warn");
    return;
  }
  log(`원격 명령 실행: ${message.cmd}`);
  const result = await action();
  if (link && link.isOpen) {
    try {
      await link.postJson("/dev/report", { kind: message.cmd, id: message.id, report: result });
    } catch (e) {
      log(`원격 명령 결과를 보내지 못했습니다: ${premiere.errorText(e)}`, "warn");
    }
  }
}

// ── 시작 ──────────────────────────────────────────────────────

function init() {
  document.title = identity.appName;
  $("app-name").textContent = identity.appName;
  $("btn-launch").textContent = `${identity.appName} 실행`;
  const version = uxp.host ? `Premiere ${uxp.host.version}` : "";
  const uxpVersion = uxp.versions && uxp.versions.uxp ? ` · UXP ${uxp.versions.uxp}` : "";
  $("host-info").textContent = `${version}${uxpVersion} · 플러그인 ${identity.pluginVersion}`;

  $("btn-find").addEventListener("click", findAction);
  $("btn-launch").addEventListener("click", launchAction);
  $("btn-cancel-wait").addEventListener("click", () => {
    waitCancelled = true;
  });
  $("btn-conn-test").addEventListener("click", connectionTestAction);
  $("btn-progress-test").addEventListener("click", progressTestAction);
  $("btn-read").addEventListener("click", readClipsAction);
  $("btn-captions").addEventListener("click", captionsAction);
  $("btn-selftest").addEventListener("click", selfTestAction);

  log(`패널 시작 (${$("host-info").textContent})`);
  connect(false);
}

init();
