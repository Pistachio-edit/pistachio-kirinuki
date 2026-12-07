// 선택한 클립 정보 정리 — Premiere와 상관없는 순수 계산만 둔다 (자동 테스트 대상).
//
// 클립 정보(raw item) 형식 — premiere.js 의 readTrackItem() 이 만든다:
//   { name, kind: "video"|"audio", trackIndex, start, end, inPoint, outPoint,
//     speed, reversed, mediaPath, projectItemId, isSequence, isMulticam, isMerged,
//     isOffline, isAdjustmentLayer, readErrors: [] }
//   시간은 모두 초 단위. start/end = 타임라인 위치, inPoint/outPoint = 원본 파일 안의 구간.
"use strict";

/** 시간 비교 허용 오차(초) */
const TIME_EPSILON = 0.001;

function trackLabel(kind, trackIndex) {
  const prefix = kind === "audio" ? "A" : "V";
  return trackIndex >= 0 ? `${prefix}${trackIndex + 1}` : `${prefix}?`;
}

function keyTime(seconds) {
  // 영상과 소리의 시간 단위(프레임/샘플)가 달라도 같은 클립으로 묶이도록 10ms 단위로 비교
  return Math.round(Number(seconds || 0) * 100);
}

/**
 * 같은 원본·같은 위치의 영상+소리(연결된 클립)를 하나로 묶는다.
 * Premiere에서 영상 클립을 선택하면 연결된 소리 클립도 함께 선택되기 때문.
 */
function mergeLinkedItems(rawItems) {
  const groups = new Map();
  for (const item of rawItems || []) {
    const source = item.mediaPath || item.projectItemId || item.name || "";
    const key = [source, keyTime(item.start), keyTime(item.end), keyTime(item.inPoint)].join("|");
    let clip = groups.get(key);
    if (!clip) {
      clip = Object.assign({}, item, { tracks: [], kinds: [], readErrors: [] });
      groups.set(key, clip);
    }
    clip.tracks.push(trackLabel(item.kind, item.trackIndex));
    if (!clip.kinds.includes(item.kind)) clip.kinds.push(item.kind);
    for (const flag of ["isSequence", "isMulticam", "isMerged", "isOffline", "reversed"]) {
      if (item[flag]) clip[flag] = true;
    }
    if (item.speed !== undefined && !isNormalSpeed(item.speed)) clip.speed = item.speed;
    clip.readErrors = clip.readErrors.concat(item.readErrors || []);
  }
  const clips = Array.from(groups.values());
  clips.sort((a, b) => a.start - b.start || a.tracks[0].localeCompare(b.tracks[0]));
  return clips;
}

/** 속도 100% 인지 (Premiere는 100% 를 1 로 알려 준다) */
function isNormalSpeed(speed) {
  if (speed === undefined || speed === null || Number.isNaN(Number(speed))) return true; // 못 읽으면 판단 보류
  return Math.abs(Number(speed) - 1) < 1e-4;
}

/** 지원하지 않는 클립이면 이유 목록, 지원하면 빈 목록 (SPEC.md 4.3 — 1차 버전은 속도 100%인 일반 클립만) */
function unsupportedReasons(clip) {
  const reasons = [];
  if (clip.isSequence) reasons.push("중첩 시퀀스(시퀀스 안에 넣은 시퀀스)는 아직 지원하지 않습니다.");
  if (clip.isMulticam) reasons.push("멀티캠 클립은 아직 지원하지 않습니다.");
  if (clip.isMerged) reasons.push("병합 클립은 아직 지원하지 않습니다.");
  if (clip.reversed) reasons.push("거꾸로 재생하는 클립은 아직 지원하지 않습니다.");
  if (!isNormalSpeed(clip.speed)) {
    const percent = Math.round(Number(clip.speed) * 100);
    reasons.push(`속도를 바꾼 클립(${percent}%)은 아직 지원하지 않습니다.`);
  }
  if (!clip.isSequence && !clip.mediaPath) {
    reasons.push("원본 파일이 없는 클립입니다 (그래픽, 색상 매트, 조정 레이어 등).");
  }
  if (clip.isOffline) reasons.push("원본 파일을 찾을 수 없습니다 (오프라인 미디어).");
  if (!(clip.end - clip.start > TIME_EPSILON)) reasons.push("길이가 0인 클립입니다.");
  return reasons;
}

function overlaps(a, b) {
  return a.start < b.end - TIME_EPSILON && b.start < a.end - TIME_EPSILON;
}

/** 시간이 겹치는 클립 쌍 [[먼저 시작한 클립, 나중 클립], …] */
function findOverlapPairs(clips) {
  const sorted = sortForCaptions(clips);
  const pairs = [];
  for (let i = 0; i < sorted.length; i += 1) {
    for (let j = i + 1; j < sorted.length; j += 1) {
      if (sorted[j].start >= sorted[i].end - TIME_EPSILON) break;
      if (overlaps(sorted[i], sorted[j])) pairs.push([sorted[i], sorted[j]]);
    }
  }
  return pairs;
}

/** 먼저 시작한 클립이 앞에 오도록 정렬 (같으면 긴 클립 먼저) */
function sortForCaptions(clips) {
  return (clips || []).slice().sort((a, b) => a.start - b.start || b.end - a.end);
}

/** ranges 에서 [cutStart, cutEnd] 부분을 빼낸다 */
function subtractRange(ranges, cutStart, cutEnd) {
  const result = [];
  for (const [s, e] of ranges) {
    if (cutEnd <= s || cutStart >= e) {
      result.push([s, e]);
      continue;
    }
    if (cutStart > s) result.push([s, cutStart]);
    if (cutEnd < e) result.push([cutEnd, e]);
  }
  return result;
}

/**
 * 클립마다 자막을 올릴 타임라인 구간.
 * 겹치는 구간은 먼저 시작한 클립이 가진다 (SPEC.md 4.3 — 겹치는 구간 처리).
 * 반환: Map(clip → [[start, end], …])
 */
function captionRanges(clips) {
  const owned = new Map();
  const taken = [];
  for (const clip of sortForCaptions(clips)) {
    let ranges = [[clip.start, clip.end]];
    for (const [s, e] of taken) ranges = subtractRange(ranges, s, e);
    owned.set(clip, ranges);
    taken.push([clip.start, clip.end]);
  }
  return owned;
}

/** 이보다 짧게 잘린 자막 조각은 버린다 (초) */
const MIN_CUE_SECONDS = 0.1;

/**
 * 여러 클립의 자막을 타임라인 시간 하나로 모은다.
 * cuesForClip(clip) → 클립 처음부터 잰 자막 [{ start, end, text }]
 * 반환: 타임라인 시간 자막 [{ start, end, text, clipIndex }] (clipIndex = clips 안 순서)
 */
function buildTimelineCues(clips, cuesForClip) {
  const owned = captionRanges(clips);
  const result = [];
  (clips || []).forEach((clip, clipIndex) => {
    for (const cue of cuesForClip(clip) || []) {
      const start = clip.start + cue.start;
      const end = Math.min(clip.start + cue.end, clip.end);
      for (const [s, e] of owned.get(clip) || []) {
        const pieceStart = Math.max(start, s);
        const pieceEnd = Math.min(end, e);
        if (pieceEnd - pieceStart >= MIN_CUE_SECONDS) {
          result.push({ start: pieceStart, end: pieceEnd, text: cue.text, clipIndex });
        }
      }
    }
  });
  result.sort((a, b) => a.start - b.start);
  return result;
}

/**
 * 선택 정보를 화면·보고용으로 정리한다.
 * 반환: { clips: [...각 clip + supported, reasons], supportedCount, unsupportedCount, overlapPairs }
 */
function analyzeSelection(rawItems) {
  const clips = mergeLinkedItems(rawItems);
  for (const clip of clips) {
    clip.reasons = unsupportedReasons(clip);
    clip.supported = clip.reasons.length === 0;
  }
  const supported = clips.filter((c) => c.supported);
  return {
    clips,
    supportedCount: supported.length,
    unsupportedCount: clips.length - supported.length,
    overlapPairs: findOverlapPairs(supported),
  };
}

/**
 * 타임라인의 자막 트랙에 expected 자막이 모두 제자리에 올라갔는지 확인한다.
 * tracks: [{ index, items: [{ start, end }] }] / expected: [{ start, end }]
 * 반환: { ok, trackIndex, matched, missing: [자막…], maxDiff }
 *  - 자막 하나가 맞다 = 같은 트랙에 시작·끝이 tolerance 안으로 같은 자막이 있다
 */
function checkPlacedCues(tracks, expected, tolerance) {
  const tol = tolerance > 0 ? tolerance : 0.05;
  const want = expected || [];
  let best = null;
  for (const track of tracks || []) {
    const items = track.items || [];
    let matched = 0;
    let maxDiff = 0;
    const missing = [];
    for (const cue of want) {
      const hit = items.find((it) => Math.abs(it.start - cue.start) <= tol && Math.abs(it.end - cue.end) <= tol);
      if (hit) {
        matched += 1;
        maxDiff = Math.max(maxDiff, Math.abs(hit.start - cue.start), Math.abs(hit.end - cue.end));
      } else {
        missing.push(cue);
      }
    }
    if (!best || matched > best.matched) best = { trackIndex: track.index, matched, missing, maxDiff };
  }
  if (!best) return { ok: false, trackIndex: null, matched: 0, missing: want.slice(), maxDiff: null };
  return Object.assign(best, { ok: want.length > 0 && best.matched === want.length });
}

/** 초 → "HH:MM:SS.mmm" (화면 표시용) */
function formatTime(seconds) {
  if (seconds === undefined || seconds === null || Number.isNaN(Number(seconds))) return "?";
  const negative = seconds < 0;
  const totalMs = Math.round(Math.abs(seconds) * 1000);
  const ms = totalMs % 1000;
  const totalSec = Math.floor(totalMs / 1000);
  const p = (v, w) => String(v).padStart(w, "0");
  return (
    (negative ? "-" : "") +
    p(Math.floor(totalSec / 3600), 2) + ":" + p(Math.floor(totalSec / 60) % 60, 2) + ":" +
    p(totalSec % 60, 2) + "." + p(ms, 3)
  );
}

module.exports = {
  TIME_EPSILON,
  trackLabel,
  mergeLinkedItems,
  isNormalSpeed,
  unsupportedReasons,
  findOverlapPairs,
  captionRanges,
  buildTimelineCues,
  analyzeSelection,
  checkPlacedCues,
  formatTime,
};
