"""ffmpeg 찾기·소리 뽑기 (engine/audio.py). ffmpeg 가 없는 컴퓨터에서는 실제 뽑기 시험을 건너뛴다."""

import os
import stat
import subprocess
import sys
import wave

import pytest

from clipcaption.engine import audio
from conftest import make_tone_wav

needs_ffmpeg = pytest.mark.skipif(
    audio.find_tool("ffmpeg") is None or audio.find_tool("ffprobe") is None,
    reason="ffmpeg 가 없는 컴퓨터",
)


def make_executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_find_tool_prefers_our_own_copy(data_dir):
    """이 프로그램이 받은 ffmpeg(tools/ffmpeg)를 가장 먼저 쓴다"""
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    ours = make_executable(data_dir / "tools" / "ffmpeg" / exe)
    assert audio.find_tool("ffmpeg") == ours


def test_find_tool_none_when_missing(data_dir, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(audio, "_common_tool_dirs", lambda: [])
    assert audio.find_tool("ffmpeg") is None
    with pytest.raises(audio.AudioError, match="ffmpeg"):
        audio.require_ffmpeg()


def test_windows_common_dirs_include_winget(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    dirs = [str(d) for d in audio._common_tool_dirs()]
    assert str(tmp_path / "Microsoft" / "WinGet" / "Links") in dirs


def test_missing_file(tmp_path):
    with pytest.raises(audio.AudioError, match="찾을 수 없습니다"):
        audio.extract_audio(tmp_path / "없음.mp4", tmp_path / "out.wav")


def test_bad_range(tmp_path):
    media = make_tone_wav(tmp_path / "a.wav", 1.0)
    with pytest.raises(audio.AudioError, match="끝 시간"):
        audio.extract_audio(media, tmp_path / "out.wav", start=5, end=2)
    with pytest.raises(audio.AudioError, match="시작 시간"):
        audio.extract_audio(media, tmp_path / "out.wav", start=-1)


def read_wav_info(path):
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes() / w.getframerate()


@needs_ffmpeg
def test_extract_converts_to_16k_mono(tmp_path):
    media = make_tone_wav(tmp_path / "한글 이름 소리.wav", 3.0, rate=44100, channels=2)
    out = audio.extract_audio(media, tmp_path / "job" / "audio.wav")
    rate, channels, width, seconds = read_wav_info(out)
    assert (rate, channels, width) == (16000, 1, 2)
    assert abs(seconds - 3.0) < 0.05


@needs_ffmpeg
def test_extract_range(tmp_path):
    media = make_tone_wav(tmp_path / "long.wav", 5.0)
    out = audio.extract_audio(media, tmp_path / "part.wav", start=1.0, end=3.5)
    assert abs(read_wav_info(out)[3] - 2.5) < 0.05


@needs_ffmpeg
def test_probe(tmp_path):
    info = audio.probe(make_tone_wav(tmp_path / "a.wav", 2.0))
    assert info.has_audio and abs(info.duration - 2.0) < 0.05


@needs_ffmpeg
def test_video_without_sound_is_reported(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [str(audio.find_tool("ffmpeg")), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
         "-i", "color=c=black:s=64x64:d=1", "-c:v", "mpeg4", str(video)],
        check=True, stdin=subprocess.DEVNULL,
    )
    with pytest.raises(audio.AudioError, match="소리가 없습니다"):
        audio.extract_audio(video, tmp_path / "out.wav")


@needs_ffmpeg
def test_broken_file_is_reported(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(os.urandom(2048))
    with pytest.raises(audio.AudioError):
        audio.extract_audio(broken, tmp_path / "out.wav")


# ── 첫 키프레임 (Premiere 가 앞부분을 잘라 내는 파일, SPEC.md 4.3) ──


def make_ts_video(path, seconds=4):
    """1초마다 키프레임이 있는 영상+소리 (MPEG-TS: 중간을 잘라도 재생되는 형식)"""
    subprocess.run(
        [str(audio.find_tool("ffmpeg")), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", str(seconds), "-c:v", "mpeg4", "-g", "30", "-bf", "0", "-c:a", "aac", "-f", "mpegts", str(path)],
        check=True, stdin=subprocess.DEVNULL,
    )
    return path


@needs_ffmpeg
def test_keyframe_offset_zero_for_normal_video(tmp_path):
    assert audio.keyframe_offset(make_ts_video(tmp_path / "보통.ts")) == 0.0


@needs_ffmpeg
def test_keyframe_offset_for_video_cut_in_the_middle(tmp_path):
    """방송 녹화를 중간에서 자른 것처럼 키프레임 사이에서 시작하는 파일"""
    data = make_ts_video(tmp_path / "전체.ts").read_bytes()
    packets = len(data) // 188  # MPEG-TS 는 188바이트 조각이라 조각 경계에서 자르면 그대로 재생된다
    cut = tmp_path / "중간부터.ts"
    cut.write_bytes(data[(packets * 3 // 8) * 188:])
    offset = audio.keyframe_offset(cut)
    assert offset is not None and 0.0 < offset < 1.1  # 다음 키프레임까지 (1초 간격)


def test_keyframe_offset_zero_for_sound_only(tmp_path):
    if audio.find_tool("ffprobe") is None:
        pytest.skip("ffprobe 가 없는 컴퓨터")
    assert audio.keyframe_offset(make_tone_wav(tmp_path / "a.wav", 1.0)) == 0.0


def test_keyframe_offset_unknown_without_ffprobe(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "find_tool", lambda name: None)
    assert audio.keyframe_offset(tmp_path / "a.mp4") is None


def fake_ffprobe(monkeypatch, streams, packets):
    def run(ffprobe, media, *args):
        return {"packets": packets} if "-select_streams" in args else {"streams": streams}

    monkeypatch.setattr(audio, "find_tool", lambda name: "ffprobe")
    monkeypatch.setattr(audio, "_ffprobe_json", run)


def test_keyframe_offset_measured_from_sound_start(monkeypatch, tmp_path):
    fake_ffprobe(monkeypatch,
                 [{"codec_type": "video", "start_time": "10.0"}, {"codec_type": "audio", "start_time": "10.2"}],
                 [{"pts_time": "10.0", "flags": "__"}, {"pts_time": "11.383", "flags": "K_"}])
    assert audio.keyframe_offset(tmp_path / "a.mp4") == 1.183


def test_keyframe_offset_ignores_album_art(monkeypatch, tmp_path):
    fake_ffprobe(monkeypatch,
                 [{"codec_type": "audio", "start_time": "0"}, {"codec_type": "video", "disposition": {"attached_pic": 1}}],
                 [])
    assert audio.keyframe_offset(tmp_path / "a.m4a") == 0.0


def test_keyframe_offset_unknown_when_no_keyframe_found(monkeypatch, tmp_path):
    fake_ffprobe(monkeypatch, [{"codec_type": "video", "start_time": "0"}], [{"pts_time": "0.0", "flags": "__"}])
    assert audio.keyframe_offset(tmp_path / "a.mp4") is None
