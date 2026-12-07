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
