// 자동 점검 (개발·업데이트 확인용).
// 시험용 프로젝트를 새로 만들어 클립 3개를 놓고 → 모두 선택 → 정보 읽기
// → B·C만 다시 선택 → 테스트 자막 준비 → (사람이 원본 모니터의 [덮어쓰기]를 한 번 누름) → 자막 위치 확인.
// docs/premiere-checklist.md 의 확인 항목 대부분을 Premiere가 업데이트될 때마다 빠르게 확인할 수 있다.
//
// 시험 배치 (테스트 서버가 만든 미디어 사용):
//   A  영상+소리 8초  → V1/A1, 0초    (정보 읽기만 확인)
//   B  소리만   5초  → A2,    10초   자막 10~15초 (3개)
//   C  영상+소리 6초  → V1/A1, 12초   B와 12~15초가 겹침 → 먼저 시작한 B가 그 구간을 가짐 → 자막 15~18초 (2개)
// 자막은 B·C만 올려서, 첫 자막이 0초가 아닌 경우(10초)와 겹치는 구간 처리를 함께 확인한다.
"use strict";

const premiere = require("./premiere.js");
const { analyzeSelection, checkPlacedCues, formatTime } = require("./clips.js");
const { prepareTestCaptions } = require("./captions.js");

const LAYOUT = [
  { key: "a", start: 0, trackIndex: 0 },
  { key: "b", start: 10, trackIndex: 1 },
  { key: "c", start: 12, trackIndex: 0 },
];

/** B·C를 선택했을 때 나와야 하는 자막 위치 (타임라인 초) */
const EXPECTED_CUES = [
  [10, 11.667], [11.667, 13.333], [13.333, 15],
  [15, 16], [16, 18],
];
const CAPTION_KEYS = ["b", "c"];

/** 보고서(JSON)에 넣어도 되는 단순한 값인지 (Premiere 객체는 넣지 않는다) */
function isPlainData(value) {
  if (value === undefined || value === null) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || Array.isArray(value);
}

function near(a, b, tolerance) {
  return Math.abs(Number(a) - Number(b)) <= (tolerance || 0.05);
}

/**
 * waitForOverwrite(plan, sequence) → captions.waitForPlacedCaptions() 결과.
 * 화면(main.js)이 안내를 띄우고 사람이 [덮어쓰기]를 누를 때까지 기다린다.
 */
async function runSelfTest(link, log, onStep, waitForOverwrite) {
  const ppro = premiere.ppro;
  const uxp = require("uxp");
  const report = {
    premiereVersion: uxp.host && uxp.host.version,
    uxpVersion: uxp.versions && uxp.versions.uxp,
    startedAt: new Date().toISOString(),
    steps: [],
  };
  const step = async (name, fn) => {
    if (onStep) onStep(name);
    log(`[자동 점검] ${name}…`);
    const entry = { name, ok: false };
    report.steps.push(entry);
    try {
      const detail = await fn();
      entry.ok = true;
      if (isPlainData(detail)) entry.detail = detail;
      return detail;
    } catch (e) {
      entry.error = premiere.errorText(e);
      log(`[자동 점검] ${name} 실패: ${entry.error}`, "error");
      throw e;
    }
  };

  try {
    if (!link || !link.isOpen) throw new premiere.UserError("자동 점검은 테스트 서버와 연결되어 있어야 합니다.");

    const media = await step("테스트 미디어 받기", () => link.getJson("/dev/test-media", 120000));
    const byKey = {};
    for (const file of media.files) byKey[file.key] = file;
    for (const slot of LAYOUT) {
      if (!byKey[slot.key]) throw new Error(`테스트 미디어 "${slot.key}" 가 없습니다`);
    }

    const project = await step("시험용 프로젝트 만들기", async () => {
      const created = await ppro.Project.createProject(media.project_path);
      if (!created) throw new Error("프로젝트를 만들지 못했습니다");
      return created;
    });
    report.projectPath = media.project_path;

    const items = await step("미디어 가져오기", async () => {
      const out = {};
      for (const slot of LAYOUT) out[slot.key] = await premiere.importFile(project, byKey[slot.key].path, null);
      return out;
    });

    const sequence = await step("시퀀스 만들기 (A를 0초에)", async () => {
      const clipA = ppro.ClipProjectItem.cast(items.a);
      const seq = await project.createSequenceFromMedia("자동 점검", [clipA], null);
      if (!seq) throw new Error("시퀀스를 만들지 못했습니다");
      await project.setActiveSequence(seq);
      return seq;
    });

    await step("클립 놓기 (B는 10초 A2, C는 12초 V1/A1)", async () => {
      for (const slot of LAYOUT.slice(1)) {
        const ok = premiere.placeProjectItem(project, sequence, items[slot.key], slot.start, slot.trackIndex, "overwrite", "자동 점검: 클립 놓기");
        if (!ok) throw new Error(`클립 ${slot.key.toUpperCase()} 를 놓지 못했습니다`);
      }
    });

    const placed = await step("클립 선택하기", async () => {
      const trackItems = [];
      for (const [kind, index] of [["video", 0], ["audio", 0], ["audio", 1]]) {
        trackItems.push(...(await premiere.getTrackClips(sequence, kind, index)));
      }
      if (trackItems.length === 0) throw new Error("타임라인에 클립이 없습니다");
      if (!premiere.selectTrackItems(sequence, trackItems)) throw new Error("선택하지 못했습니다");
      return { trackItemCount: trackItems.length };
    });
    report.trackItemCount = placed.trackItemCount;

    const selection = await step("선택 클립 정보 읽기", () => premiere.readSelectedItems({ project, sequence }));
    const analysis = analyzeSelection(selection.raw);
    report.frameRate = selection.frameRate;
    report.rawItems = selection.raw;
    report.clips = analysis.clips.map((c) => ({
      name: c.name,
      tracks: c.tracks,
      start: c.start,
      end: c.end,
      inPoint: c.inPoint,
      outPoint: c.outPoint,
      speed: c.speed,
      mediaPath: c.mediaPath,
      supported: c.supported,
      reasons: c.reasons,
    }));

    await step("읽은 정보가 맞는지 확인", async () => {
      const problems = [];
      if (analysis.clips.length !== LAYOUT.length) {
        problems.push(`클립 수 ${analysis.clips.length}개 (예상 ${LAYOUT.length}개)`);
      }
      for (const slot of LAYOUT) {
        const file = byKey[slot.key];
        const clip = analysis.clips.find((c) => near(c.start, slot.start));
        if (!clip) {
          problems.push(`${slot.start}초에 시작하는 클립이 없음`);
          continue;
        }
        if (!near(clip.end, slot.start + file.duration)) problems.push(`${slot.key}: 끝 ${formatTime(clip.end)} (예상 ${formatTime(slot.start + file.duration)})`);
        if (!near(clip.inPoint, 0)) problems.push(`${slot.key}: 원본 시작 ${formatTime(clip.inPoint)} (예상 0)`);
        if (!near(clip.outPoint, file.duration)) problems.push(`${slot.key}: 원본 끝 ${formatTime(clip.outPoint)} (예상 ${formatTime(file.duration)})`);
        if (clip.mediaPath.replace(/\\/g, "/").toLowerCase() !== file.path.replace(/\\/g, "/").toLowerCase()) {
          problems.push(`${slot.key}: 파일 경로 다름 (${clip.mediaPath})`);
        }
        if (!clip.supported) problems.push(`${slot.key}: 지원 안 함으로 판단됨 — ${clip.reasons.join(" ")}`);
      }
      if (analysis.overlapPairs.length !== 1) problems.push(`겹치는 클립 쌍 ${analysis.overlapPairs.length}개 (예상 1개)`);
      if (problems.length) throw new Error(problems.join(" / "));
      return { clipCount: analysis.clips.length, overlapPairs: analysis.overlapPairs.length };
    });

    const captionAnalysis = await step("자막 올릴 클립만 다시 선택 (B, C)", async () => {
      const starts = CAPTION_KEYS.map((key) => LAYOUT.find((slot) => slot.key === key).start);
      const trackItems = [];
      for (const [kind, index] of [["video", 0], ["audio", 0], ["audio", 1]]) {
        for (const item of await premiere.getTrackClips(sequence, kind, index)) {
          const start = (await item.getStartTime()).seconds;
          if (starts.some((s) => near(s, start))) trackItems.push(item);
        }
      }
      if (!premiere.selectTrackItems(sequence, trackItems)) throw new Error("선택하지 못했습니다");
      const reselected = analyzeSelection((await premiere.readSelectedItems({ project, sequence })).raw);
      if (reselected.supportedCount !== CAPTION_KEYS.length) {
        throw new Error(`선택된 클립 ${reselected.supportedCount}개 (예상 ${CAPTION_KEYS.length}개)`);
      }
      return reselected;
    });

    const plan = await step("테스트 자막 준비 (SRT 저장·가져오기·원본 모니터·재생 위치)", async () => {
      const result = await prepareTestCaptions(captionAnalysis, { project, sequence, frameRate: selection.frameRate }, { link, log });
      const problems = [];
      if (result.srt.savedBy !== "앱") problems.push(`SRT 저장: ${result.srt.savedBy} (예상: 앱)`);
      if (!near(result.srt.placeAt, EXPECTED_CUES[0][0])) {
        problems.push(`올릴 위치 ${formatTime(result.srt.placeAt)} (예상 ${formatTime(EXPECTED_CUES[0][0])})`);
      }
      if (result.cues.length !== EXPECTED_CUES.length) problems.push(`자막 ${result.cues.length}개 (예상 ${EXPECTED_CUES.length}개)`);
      EXPECTED_CUES.forEach(([s, e], i) => {
        const cue = result.cues[i];
        if (cue && !(near(cue.start, s, 0.01) && near(cue.end, e, 0.01))) {
          problems.push(`자막 ${i + 1}: ${formatTime(cue.start)}~${formatTime(cue.end)} (예상 ${formatTime(s)}~${formatTime(e)})`);
        }
      });
      if (problems.length) throw new Error(problems.join(" / "));
      return result;
    });
    report.captionPlan = {
      srt: plan.srt,
      cues: plan.cues,
      warnings: plan.warnings,
      captionTracksBefore: plan.before.length,
    };

    const waited = await step("[덮어쓰기] 기다리기 — 원본 모니터의 [덮어쓰기]를 눌러 주세요", async () => {
      const result = await waitForOverwrite(plan, sequence);
      if (result.cancelled) throw new Error("기다리기를 그만두었습니다");
      if (result.timedOut) throw new Error(result.changed ? "자막이 올라왔지만 위치가 맞지 않습니다" : "시간 안에 자막이 올라오지 않았습니다");
      return { waitedMs: result.waitedMs };
    });
    report.waitedMs = waited.waitedMs;
    report.captionTracks = await premiere.readCaptionTracks(sequence);

    await step("자막 위치 확인", async () => {
      const tracks = report.captionTracks;
      const check = checkPlacedCues(tracks, plan.cues, plan.tolerance);
      report.captionCheck = check;
      if (!check.ok) {
        throw new Error(`자막 ${plan.cues.length}개 중 ${check.matched}개만 제자리에 있음`);
      }
      const all = tracks[check.trackIndex].items;
      const stray = all.filter((it) => !plan.cues.some((c) => near(c.start, it.start, plan.tolerance) && near(c.end, it.end, plan.tolerance)));
      if (stray.length) throw new Error(`예상하지 않은 자막 ${stray.length}개가 있음`);
      return { matched: check.matched, maxDiffMs: Math.round(check.maxDiff * 1000), captionTrack: check.trackIndex + 1 };
    });
    report.ok = true;
  } catch (e) {
    report.ok = false;
    report.error = premiere.errorText(e);
  }
  report.finishedAt = new Date().toISOString();
  if (link && link.isOpen) {
    try {
      await link.postJson("/dev/report", { kind: "selftest", report });
    } catch (e) {
      log(`점검 결과를 앱에 보내지 못했습니다: ${premiere.errorText(e)}`, "warn");
    }
  }
  return report;
}

module.exports = { runSelfTest, LAYOUT, EXPECTED_CUES };
