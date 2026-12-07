// 자막(SRT) 글자 만들기 + 1단계 검증용 테스트 자막.
"use strict";

function pad(value, width) {
  return String(value).padStart(width, "0");
}

/** 초 → SRT 시간 표기 "HH:MM:SS,mmm" */
function formatSrtTime(seconds) {
  const totalMs = Math.max(0, Math.round(seconds * 1000));
  const ms = totalMs % 1000;
  const totalSec = Math.floor(totalMs / 1000);
  return (
    pad(Math.floor(totalSec / 3600), 2) + ":" +
    pad(Math.floor(totalSec / 60) % 60, 2) + ":" +
    pad(totalSec % 60, 2) + "," +
    pad(ms, 3)
  );
}

/** 자막에 넣을 이름 정리: 줄바꿈 제거, 너무 길면 자르기 */
function cleanLabel(label) {
  const text = String(label || "").replace(/[\r\n\t]+/g, " ").replace(/\s+/g, " ").trim();
  return text.length > 40 ? text.slice(0, 39) + "…" : text;
}

/**
 * 길이(초)를 비슷한 길이의 자막 블록으로 나눈다. 블록 사이에 빈틈이 없고,
 * 첫 블록은 0초에서 시작해 마지막 블록은 정확히 끝(duration)에서 끝난다.
 * → 타임라인에서 자막의 처음·끝이 클립의 처음·끝과 맞는지 확인하기 쉽다.
 */
function makeTestBlocks(durationSeconds, blockSeconds) {
  const duration = Number(durationSeconds);
  const step = Number(blockSeconds) > 0 ? Number(blockSeconds) : 2;
  if (!(duration > 0)) return [];
  const durationMs = Math.round(duration * 1000);
  const count = Math.max(1, Math.round(duration / step));
  const blocks = [];
  for (let i = 0; i < count; i += 1) {
    const startMs = Math.round((durationMs * i) / count);
    const endMs = Math.round((durationMs * (i + 1)) / count);
    blocks.push({ index: i + 1, count, start: startMs / 1000, end: endMs / 1000 });
  }
  return blocks;
}

/** 클립 하나의 테스트 자막 — 시간은 클립 처음부터 잰 초 */
function makeTestCues(label, durationSeconds, blockSeconds) {
  const name = cleanLabel(label) || "클립";
  return makeTestBlocks(durationSeconds, blockSeconds).map((b) => ({
    start: b.start,
    end: b.end,
    text: `${name} — 테스트 자막 ${b.index}/${b.count}`,
  }));
}

/** 자막 목록 [{ start, end, text }] → SRT 글자 (번호는 1부터, 시간 순서대로) */
function cuesToSrt(cues) {
  return (cues || [])
    .slice()
    .sort((a, b) => a.start - b.start)
    .map((c, i) => `${i + 1}\n${formatSrtTime(c.start)} --> ${formatSrtTime(c.end)}\n${c.text}\n`)
    .join("\n");
}

/**
 * 타임라인 시간으로 된 자막 목록 → Premiere에 올릴 SRT.
 *
 * 1단계에서 확인한 Premiere의 SRT 처리 방식에 맞춘다:
 *  - SRT의 첫 자막 앞 빈 시간은 없애고 당겨 붙인다
 *    → 첫 자막이 0초가 되도록 모든 시간을 당기고, 원래 첫 자막 위치(placeAt)에 올린다.
 *  - 자막 시간을 프레임 단위로 내림한다 (30fps에서 13.333초 → 13.3초)
 *    → frameRate 를 주면 시간을 가장 가까운 프레임에 맞추고, 내림해도 그 프레임이 되는 ms 를 쓴다.
 * 반환: { text, placeAt, end, count, cues } — placeAt·end·cues 는 타임라인 초 (프레임에 맞춘 값)
 */
function makeTimelineSrt(cues, frameRate) {
  const fps = Number(frameRate) > 0 ? Number(frameRate) : null;
  const toFrame = (seconds) => Math.round(seconds * fps);
  const sorted = (cues || [])
    .map((c) => (fps ? Object.assign({}, c, { start: toFrame(c.start) / fps, end: toFrame(c.end) / fps }) : Object.assign({}, c)))
    .filter((c) => c.end > c.start)
    .sort((a, b) => a.start - b.start);
  if (sorted.length === 0) return { text: "", placeAt: null, end: null, count: 0, cues: [] };
  const placeAt = sorted[0].start;
  // SRT 안의 시간(초). 프레임 모드에서는 "이 ms 를 프레임으로 내림하면 원하는 프레임"이 되도록,
  // 프레임 시작점에서 1/100 프레임 안쪽으로 올림한다 (29.97fps 처럼 나누어떨어지지 않는 경우의 계산 오차 대비)
  const srtSeconds = fps
    ? (t) => {
        const frame = toFrame(t) - toFrame(placeAt);
        return frame === 0 ? 0 : Math.ceil(((frame + 0.01) * 1000) / fps) / 1000;
      }
    : (t) => t - placeAt;
  const shifted = sorted.map((c) => ({ start: srtSeconds(c.start), end: srtSeconds(c.end), text: c.text }));
  return {
    text: cuesToSrt(shifted),
    placeAt,
    end: Math.max(...sorted.map((c) => c.end)),
    count: sorted.length,
    cues: sorted,
  };
}

module.exports = { formatSrtTime, cleanLabel, makeTestBlocks, makeTestCues, cuesToSrt, makeTimelineSrt };
