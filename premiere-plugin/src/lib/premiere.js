// Premiere Pro UXP API 호출 모음 (Premiere 25.6 이상).
// 공식 API 설명: https://developer.adobe.com/premiere-pro/uxp/ppro-reference/
"use strict";

const ppro = require("premierepro");

/** 사용자에게 그대로 보여 줄 수 있는 오류 */
class UserError extends Error {}

async function safe(fn, fallback) {
  try {
    const value = await fn();
    return value === undefined ? fallback : value;
  } catch (e) {
    return fallback;
  }
}

function errorText(e) {
  if (!e) return "알 수 없는 오류";
  return e.message ? e.message : String(e);
}

async function getActiveContext() {
  const project = await ppro.Project.getActiveProject();
  if (!project) throw new UserError("열린 프로젝트가 없습니다. Premiere에서 프로젝트를 열어 주세요.");
  const sequence = await project.getActiveSequence();
  if (!sequence) throw new UserError("열린 시퀀스가 없습니다. 타임라인에 시퀀스를 열어 주세요.");
  return { project, sequence };
}

/** 시퀀스 프레임레이트 (예: 29.97). 못 읽으면 null */
async function getFrameRate(sequence) {
  return safe(async () => {
    const settings = await sequence.getSettings();
    const rate = await settings.getVideoFrameRate();
    return rate && rate.value > 0 ? rate.value : null;
  }, null);
}

/** 타임라인 클립(track item) 하나의 정보를 읽는다. 하나가 실패해도 나머지는 읽는다. */
async function readTrackItem(item) {
  const info = {
    kind: typeof item.createAddVideoTransitionAction === "function" ? "video" : "audio",
    readErrors: [],
  };
  const read = async (field, fn, fallback) => {
    try {
      const value = await fn();
      info[field] = value === undefined ? fallback : value;
    } catch (e) {
      info[field] = fallback;
      info.readErrors.push(`${field}: ${errorText(e)}`);
    }
  };
  await read("name", () => item.getName(), "");
  await read("trackIndex", () => item.getTrackIndex(), -1);
  await read("start", async () => (await item.getStartTime()).seconds, 0);
  await read("end", async () => (await item.getEndTime()).seconds, 0);
  await read("inPoint", async () => (await item.getInPoint()).seconds, 0);
  await read("outPoint", async () => (await item.getOutPoint()).seconds, 0);
  await read("speed", () => item.getSpeed(), undefined);
  await read("reversed", async () => Boolean(await item.isSpeedReversed()), false);
  await read("isAdjustmentLayer", async () => Boolean(await item.isAdjustmentLayer()), false);

  let projectItem = null;
  try {
    projectItem = await item.getProjectItem();
  } catch (e) {
    info.readErrors.push(`projectItem: ${errorText(e)}`);
  }
  info.mediaPath = "";
  if (projectItem) {
    info.projectItemId = await safe(() => projectItem.getId(), "");
    const clip = ppro.ClipProjectItem.cast(projectItem);
    if (clip) {
      await read("isSequence", async () => Boolean(await clip.isSequence()), false);
      await read("isMulticam", async () => Boolean(await clip.isMulticamClip()), false);
      await read("isMerged", async () => Boolean(await clip.isMergedClip()), false);
      await read("isOffline", async () => Boolean(await clip.isOffline()), false);
      if (!info.isSequence) await read("mediaPath", () => clip.getMediaFilePath(), "");
    }
  }
  return info;
}

/** 지금 타임라인에서 선택한 클립들의 정보 (context 를 주면 그 프로젝트·시퀀스에서) */
async function readSelectedItems(context) {
  const { project, sequence } = context || (await getActiveContext());
  const selection = await sequence.getSelection();
  const trackItems = selection ? await selection.getTrackItems() : [];
  const raw = [];
  for (const item of trackItems || []) raw.push(await readTrackItem(item));
  return {
    project,
    sequence,
    sequenceName: sequence.name,
    frameRate: await getFrameRate(sequence),
    raw,
  };
}

/** 자막 트랙과 그 위의 자막 위치 */
async function readCaptionTracks(sequence) {
  const count = await sequence.getCaptionTrackCount();
  const tracks = [];
  for (let i = 0; i < count; i += 1) {
    const track = await sequence.getCaptionTrack(i);
    const items = (await track.getTrackItems(ppro.Constants.TrackItemType.CLIP, false)) || [];
    const times = [];
    for (const it of items) {
      times.push({
        start: (await it.getStartTime()).seconds,
        end: (await it.getEndTime()).seconds,
      });
    }
    tracks.push({ index: i, name: await safe(() => track.name, ""), items: times });
  }
  return tracks;
}

/** 실행 취소(Ctrl+Z) 한 번으로 되돌릴 수 있게 작업을 묶어 실행한다 */
function runTransaction(project, undoName, addActions) {
  let ok = false;
  project.lockedAccess(() => {
    ok = project.executeTransaction((compoundAction) => {
      for (const action of addActions()) compoundAction.addAction(action);
    }, undoName);
  });
  return ok;
}

function samePath(a, b) {
  const norm = (p) => String(p || "").replace(/\\/g, "/").toLowerCase();
  return norm(a) !== "" && norm(a) === norm(b);
}

function asFolder(projectItem) {
  try {
    const folder = ppro.FolderItem.cast(projectItem);
    return folder && typeof folder.getItems === "function" ? folder : null;
  } catch (e) {
    return null;
  }
}

function isBin(projectItem) {
  const types = ppro.Constants && ppro.Constants.ProjectItemType;
  if (types && types.BIN !== undefined && projectItem.type !== undefined) {
    return projectItem.type === types.BIN;
  }
  return asFolder(projectItem) !== null && ppro.ClipProjectItem.cast(projectItem) === null;
}

/** 프로젝트 최상위에 이름이 binName 인 저장소(bin)를 찾고, 없으면 만든다 */
async function ensureBin(project, binName) {
  const root = await project.getRootItem();
  const find = async () => {
    for (const item of await root.getItems()) {
      if (item.name === binName && isBin(item)) return item;
    }
    return null;
  };
  let bin = await find();
  if (!bin) {
    runTransaction(project, `${binName} 만들기`, () => [root.createBinAction(binName, false)]);
    bin = await find();
  }
  return bin;
}

/** 폴더(bin) 안에서 원본 경로가 path 인 항목 찾기 (하위 폴더까지) */
async function findItemByPath(folderItem, path, depth) {
  const folder = asFolder(folderItem);
  if (!folder) return null;
  for (const item of await folder.getItems()) {
    const clip = ppro.ClipProjectItem.cast(item);
    if (clip && samePath(await safe(() => clip.getMediaFilePath(), ""), path)) return item;
  }
  if ((depth || 0) > 0) {
    for (const item of await folder.getItems()) {
      if (isBin(item)) {
        const found = await findItemByPath(item, path, depth - 1);
        if (found) return found;
      }
    }
  }
  return null;
}

/** 파일을 프로젝트로 가져와 그 항목을 돌려준다 */
async function importFile(project, filePath, bin) {
  const ok = await project.importFiles([filePath], true, bin || null, false);
  if (!ok) throw new Error(`가져오기 실패: ${filePath}`);
  let item = bin ? await findItemByPath(bin, filePath, 0) : null;
  if (!item) item = await findItemByPath(await project.getRootItem(), filePath, 3);
  if (!item) throw new Error(`가져온 항목을 프로젝트에서 찾지 못했습니다: ${filePath}`);
  return item;
}

/**
 * 프로젝트 항목(영상·소리)을 타임라인 seconds(초) 위치에 올린다.
 * method: "overwrite"(덮어쓰기) 또는 "insert"(삽입). trackIndex 는 0부터.
 * 주의: 자막(SRT) 항목은 이 방법으로 올라가지 않는다 (Premiere 27.0 — 성공이라고 답하지만 아무 일도 없음).
 */
function placeProjectItem(project, sequence, projectItem, seconds, trackIndex, method, undoName) {
  const editor = ppro.SequenceEditor.getEditor(sequence);
  const time = ppro.TickTime.createWithSeconds(seconds);
  return runTransaction(project, undoName, () => [
    method === "insert"
      ? editor.createInsertProjectItemAction(projectItem, time, trackIndex, trackIndex, true)
      : editor.createOverwriteItemAction(projectItem, time, trackIndex, trackIndex),
  ]);
}

/** 항목을 원본 모니터(소스 모니터)에 연다 */
async function openInSourceMonitor(projectItem) {
  return ppro.SourceMonitor.openProjectItem(projectItem);
}

/** 타임라인 재생 위치를 seconds(초)로 옮긴다 */
async function movePlayhead(sequence, seconds) {
  return sequence.setPlayerPosition(ppro.TickTime.createWithSeconds(seconds));
}

/** 타임라인 시작(In)·끝(Out) 표시. 없으면 null (Premiere는 표시가 없을 때 음수를 돌려준다) */
async function readTimelineMarks(sequence) {
  const read = async (fn) => {
    const t = await safe(fn, null);
    return t && t.seconds >= 0 ? t.seconds : null;
  };
  return { in: await read(() => sequence.getInPoint()), out: await read(() => sequence.getOutPoint()) };
}

/** 트랙의 클립 목록 (영상: getVideoTrack, 소리: getAudioTrack) */
async function getTrackClips(sequence, kind, trackIndex) {
  const track =
    kind === "audio" ? await sequence.getAudioTrack(trackIndex) : await sequence.getVideoTrack(trackIndex);
  if (!track) return [];
  return (await track.getTrackItems(ppro.Constants.TrackItemType.CLIP, false)) || [];
}

/** 주어진 클립들을 타임라인에서 선택된 상태로 만든다 */
function selectTrackItems(sequence, trackItems) {
  let ok = false;
  ppro.TrackItemSelection.createEmptySelection((selection) => {
    for (const item of trackItems) selection.addItem(item, false);
    ok = sequence.setSelection(selection);
  });
  return ok;
}

module.exports = {
  ppro,
  UserError,
  errorText,
  getActiveContext,
  getFrameRate,
  readTrackItem,
  readSelectedItems,
  readCaptionTracks,
  runTransaction,
  ensureBin,
  findItemByPath,
  importFile,
  placeProjectItem,
  openInSourceMonitor,
  movePlayhead,
  readTimelineMarks,
  getTrackClips,
  selectTrackItems,
};
