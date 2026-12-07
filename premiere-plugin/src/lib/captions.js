// 선택 클립 위치에 테스트 자막 올리기 (1단계 검증).
//
// 1단계에서 확인한 것 (Premiere 27.0, 자세한 기록은 SPEC.md 4.3):
//  - UXP에는 자막 트랙을 만들거나 자막을 타임라인에 올리는 공개 기능이 없다.
//    가져온 SRT 항목에 "덮어쓰기/삽입" 명령을 쓰면 성공이라고 답하지만 아무 일도 일어나지 않는다.
//  - Premiere 화면의 [덮어쓰기]는 된다 (자막 트랙이 없으면 새로 만든다).
//  - Premiere는 SRT 맨 앞의 빈 시간을 없애고 당겨 붙이고, 자막 시간을 프레임 단위로 내림한다
//    → srt.js 의 makeTimelineSrt() 가 처리.
//
// 그래서 플러그인이 할 수 있는 데까지 자동으로 한다:
//   자막 만들기 → SRT 파일 저장 → 프로젝트로 가져오기 → 원본 모니터에 열기 → 재생 위치를 첫 자막 위치로
// 그다음 사용자가 원본 모니터의 [덮어쓰기] 버튼을 한 번 누르면, 플러그인이 자막이 제자리에 올라왔는지 확인한다.
// 선택한 클립이 여러 개여도 SRT 하나로 모아 한 번에 올린다.
"use strict";

const identity = require("../identity.js");
const { makeTestCues, makeTimelineSrt } = require("./srt.js");
const { buildTimelineCues, checkPlacedCues } = require("./clips.js");
const premiere = require("./premiere.js");

/** 플러그인 임시 폴더에 SRT 파일 쓰기 → 실제 파일 경로 */
async function writeSrtInPluginFolder(fileName, text) {
  const { storage } = require("uxp");
  const folder = await storage.localFileSystem.getTemporaryFolder();
  const file = await folder.createFile(fileName, { overwrite: true });
  await file.write(text, { format: storage.formats.utf8 });
  return file.nativePath;
}

/**
 * SRT 파일 저장. 앱과 연결되어 있으면 앱이 저장하고 (11단계와 같은 흐름),
 * 아니면 플러그인이 직접 저장한다.
 */
async function saveSrt(fileName, text, link, log) {
  if (link && link.isOpen) {
    try {
      const result = await link.postJson("/test-srt", { file_name: fileName, text });
      return { path: result.path, savedBy: "앱" };
    } catch (e) {
      log(`앱에서 SRT 저장 실패 → 플러그인이 직접 저장합니다: ${premiere.errorText(e)}`, "warn");
    }
  }
  return { path: await writeSrtInPluginFolder(fileName, text), savedBy: "플러그인" };
}

/** 구간 [start, end] 와 겹치는 기존 자막 수 */
function countCaptionsInRange(tracks, start, end) {
  let count = 0;
  for (const track of tracks) {
    for (const it of track.items) if (it.start < end && it.end > start) count += 1;
  }
  return count;
}

/**
 * 선택 클립의 테스트 자막을 만들어 [덮어쓰기] 직전까지 준비한다.
 * analysis: clips.analyzeSelection() 결과 / context: { project, sequence, frameRate }
 * 반환(plan): { clips, cues, srt: { path, savedBy, placeAt, end, count, fileName }, warnings, before, tolerance }
 */
async function prepareTestCaptions(analysis, context, options) {
  const { project, sequence, frameRate } = context;
  const log = (options && options.log) || (() => {});
  const link = options && options.link;

  const clips = analysis.clips.filter((c) => c.supported);
  if (clips.length === 0) throw new premiere.UserError("자막을 만들 수 있는 클립이 없습니다.");
  const srt = makeTimelineSrt(
    buildTimelineCues(clips, (clip) => makeTestCues(clip.name, clip.end - clip.start, 2)),
    frameRate
  );
  if (srt.count === 0) throw new premiere.UserError("만들 자막이 없습니다.");
  const cues = srt.cues; // 프레임에 맞춘 타임라인 위치 — 올라온 자막과 비교할 기준

  const tolerance = frameRate ? 0.5 / frameRate : 0.05; // 프레임에 맞춰 쓰므로 반 프레임보다 작게 어긋나야 맞음
  const before = await premiere.readCaptionTracks(sequence);
  const warnings = [];
  const marks = await premiere.readTimelineMarks(sequence);
  if (marks.in !== null || marks.out !== null) {
    warnings.push(
      "타임라인에 시작(In)·끝(Out) 표시가 있습니다. 덮어쓰기가 재생 위치 대신 그 표시에 맞춰 올라가므로, " +
        "타임라인을 한 번 누른 뒤 Premiere 메뉴 [마커] → [시작 및 종료 지우기]를 먼저 해 주세요."
    );
  }
  const existing = countCaptionsInRange(before, srt.placeAt, srt.end);
  if (existing > 0) {
    warnings.push(`올릴 구간에 이미 자막이 ${existing}개 있습니다. 덮어쓰면 그 자리의 자막은 새 자막으로 바뀝니다 (⌘Z / Ctrl+Z로 되돌릴 수 있음).`);
  }
  const alreadyPlaced = checkPlacedCues(before, cues, tolerance).ok;

  const fileName = `test-${Date.now()}.srt`;
  const saved = await saveSrt(fileName, srt.text, link, log);
  log(`테스트 자막 ${srt.count}개를 SRT로 저장 (${saved.savedBy})`);
  const bin = await premiere.ensureBin(project, `${identity.appName} 자막`);
  const item = await premiere.importFile(project, saved.path, bin);
  if (!(await premiere.openInSourceMonitor(item))) throw new Error("자막 파일을 원본 모니터에 열지 못했습니다.");
  if (!(await premiere.movePlayhead(sequence, srt.placeAt))) throw new Error("재생 위치를 옮기지 못했습니다.");
  log(`원본 모니터에 ${fileName} 열기, 재생 위치 → ${srt.placeAt.toFixed(3)}초`);

  return {
    clips,
    cues,
    srt: { path: saved.path, savedBy: saved.savedBy, placeAt: srt.placeAt, end: srt.end, count: srt.count, fileName },
    warnings,
    alreadyPlaced,
    before,
    tolerance,
  };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * 사용자가 [덮어쓰기]를 눌러 자막이 제자리에 올라올 때까지 기다린다.
 * 자막 트랙이 준비 때와 달라지고, 모든 자막이 제 위치에 있으면 성공.
 * 반환: { ok, check, waitedMs, cancelled, timedOut, captionTracks }
 */
async function waitForPlacedCaptions(sequence, plan, options) {
  const timeoutMs = (options && options.timeoutMs) || 180000;
  const intervalMs = (options && options.intervalMs) || 1000;
  const isCancelled = (options && options.isCancelled) || (() => false);
  const onTick = (options && options.onTick) || (() => {});
  const beforeText = JSON.stringify(plan.before);
  const startedAt = Date.now();
  let tracks = plan.before;
  let check = null;
  for (;;) {
    tracks = await premiere.readCaptionTracks(sequence);
    const changed = JSON.stringify(tracks) !== beforeText;
    check = checkPlacedCues(tracks, plan.cues, plan.tolerance);
    const waitedMs = Date.now() - startedAt;
    if (changed && check.ok) return { ok: true, check, waitedMs, captionTracks: tracks };
    if (isCancelled()) return { ok: false, cancelled: true, check, waitedMs, captionTracks: tracks };
    if (waitedMs >= timeoutMs) return { ok: false, timedOut: true, changed, check, waitedMs, captionTracks: tracks };
    onTick(waitedMs);
    await sleep(intervalMs);
  }
}

module.exports = { prepareTestCaptions, waitForPlacedCaptions, saveSrt, writeSrtInPluginFolder, countCaptionsInRange };
