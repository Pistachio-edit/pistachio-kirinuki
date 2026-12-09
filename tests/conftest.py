"""여러 테스트가 함께 쓰는 도우미.

- load_script(): scripts/ 폴더의 파이썬 파일을 불러온다 (scripts 는 패키지가 아니라서).
- plugin_js: Premiere 플러그인의 자바스크립트(premiere-plugin/src)를 V8 엔진(mini-racer)으로 실행한다.
  Premiere 없이 시험할 수 있는 순수 계산(자막 시간, 클립 정리 등)만 대상으로 한다.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_ROOT / "premiere-plugin" / "src"


def load_script(name: str):
    """scripts/<name>.py 를 모듈로 불러온다"""
    module_name = f"_scripts_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Premiere 안에서만 있는 모듈은 빈 것으로 대신한다 (불러오기만 되면 됨)
_STUB_MODULES = {
    "premierepro": "module.exports = {};",
    "uxp": "module.exports = { host: {}, versions: {} };",
}

_LOADER = r"""
globalThis.console = globalThis.console || { log() {}, warn() {}, error() {} };
function __resolve(from, name) {
  if (!name.startsWith(".")) return name;
  const parts = from.split("/").slice(0, -1);
  for (const seg of name.split("/")) {
    if (seg === "." || seg === "") continue;
    if (seg === "..") parts.pop();
    else parts.push(seg);
  }
  let path = parts.join("/");
  if (!path.startsWith("/")) path = "/" + path;
  return path.endsWith(".js") ? path : path + ".js";
}
const __cache = {};
function __requireFrom(from) {
  return (name) => {
    const path = __resolve(from, name);
    if (__cache[path]) return __cache[path].exports;
    const factory = __sources[path];
    if (!factory) throw new Error("모듈 없음: " + path);
    const module = { exports: {} };
    __cache[path] = module;
    factory(module, module.exports, __requireFrom(path));
    return module.exports;
  };
}
globalThis.load = __requireFrom("/");
"""


class PluginJs:
    """플러그인 JS 파일 묶음. call("/lib/srt.js", "formatSrtTime", 1.5) 처럼 쓴다."""

    def __init__(self) -> None:
        from py_mini_racer import MiniRacer

        from clipcaption.identity import get_identity

        builder = load_script("build_premiere_plugin")
        sources = {
            "/" + path.relative_to(PLUGIN_SRC).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted(PLUGIN_SRC.rglob("*.js"))
        }
        sources["/identity.js"] = builder.make_identity_js(get_identity(), "0.0.0-test")
        sources.update(_STUB_MODULES)
        factories = ",\n".join(
            f"{json.dumps(path)}: function (module, exports, require) {{\n{text}\n}}"
            for path, text in sources.items()
        )
        self.ctx = MiniRacer()
        self.ctx.eval(f"const __sources = {{\n{factories}\n}};\n{_LOADER}")

    def eval(self, expression: str):
        """자바스크립트 식의 결과를 JSON 으로 받아 파이썬 값으로 돌려준다"""
        return json.loads(self.ctx.eval(f"JSON.stringify({expression})"))

    def call(self, module: str, func: str, *args):
        arg_text = ", ".join(json.dumps(a, ensure_ascii=False) for a in args)
        return self.eval(f"load({json.dumps(module)})[{json.dumps(func)}]({arg_text})")


@pytest.fixture(scope="session")
def plugin_js() -> PluginJs:
    return PluginJs()


# ── 자막 엔진 테스트 도우미 (2단계) ──


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch) -> Path:
    """모든 테스트: 프리셋·텍스트 정리 목록 파일을 임시 폴더로 (사용자의 진짜 설정을 읽거나 바꾸지 않게).
    저장 폴더 전체를 바꾸지 않는 것은 진짜 AI 시험(test_engine_whisperx_real.py)이 받아 둔 모델을 써야 해서."""
    from clipcaption.engine import presets, textlists

    folder = tmp_path / "settings"
    monkeypatch.setattr(presets, "presets_path", lambda: folder / presets.FILE_NAME)
    monkeypatch.setattr(textlists, "text_lists_path", lambda: folder / textlists.FILE_NAME)
    return folder


class MemorySecrets:
    """보안 저장소 대신 쓰는 메모리 저장소 (테스트가 진짜 키체인·자격 증명 관리자를 건드리지 않게)"""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.fail = False  # True 면 저장소를 쓸 수 없는 컴퓨터처럼

    def _check(self) -> None:
        if self.fail:
            raise RuntimeError("locked")

    def get_password(self, service: str, name: str) -> str | None:
        self._check()
        return self.values.get((service, name))

    def set_password(self, service: str, name: str, value: str) -> None:
        self._check()
        self.values[(service, name)] = value

    def delete_password(self, service: str, name: str) -> None:
        self._check()
        del self.values[(service, name)]


@pytest.fixture(autouse=True)
def memory_secrets(monkeypatch) -> MemorySecrets:
    """모든 테스트: 비밀 정보(토큰)는 메모리에만 (common/secrets.py)"""
    from clipcaption.common import secrets

    store = MemorySecrets()
    monkeypatch.setattr(secrets, "_keyring", lambda: store)
    return store


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    """이 프로그램의 저장 폴더를 임시 폴더로 바꾼다 (진짜 저장 폴더를 건드리지 않게)"""
    from clipcaption.common import paths

    folder = tmp_path / "app-data"
    monkeypatch.setenv(paths.override_env_var(), str(folder))
    return folder


def make_tone_wav(path: Path, seconds: float, rate: int = 44100, channels: int = 2, freq: float = 440.0) -> Path:
    """시험용 소리 파일 (사인파) — ffmpeg 없이 만든다"""
    import math
    import struct
    import wave

    frames = bytearray()
    for i in range(int(seconds * rate)):
        sample = int(12000 * math.sin(2 * math.pi * freq * i / rate))
        frames += struct.pack("<h", sample) * channels
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    return path


def load_worker(name: str = "whisperx"):
    """engine/workers/<name>_worker.py 를 모듈로 불러온다 (AI 라이브러리는 불러오지 않는다)"""
    module_name = f"_worker_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = REPO_ROOT / "src" / "clipcaption" / "engine" / "workers" / f"{name}_worker.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
