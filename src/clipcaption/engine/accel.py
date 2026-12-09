"""가속 방법 감지 → 자막 AI 실행 방식 고르기 (SPEC.md 3장 표, 4단계).

컴퓨터의 칩·그래픽카드를 살펴서 자막 AI(Whisper + WhisperX)를 어디서 돌릴지 정한다.
사용자가 고르는 화면은 없다. 기준은 **정확도 우선**: 가속해도 CPU(float32)와 결과가 같은 방식만 쓰고,
그런 방식이 없으면 느려도 CPU로 정확하게 돈다.

    컴퓨터                 받아 적기 (Whisper)          말소리 찾기     단어 시간 맞추기
    Windows + NVIDIA       그래픽카드 (CUDA, float16)    그래픽카드      그래픽카드
    Windows + AMD·Intel    CPU (float32) — whisper.cpp 는 결과가 달라서 쓰지 않음 (4단계 확인)
    Windows, 그래픽카드 X   CPU (float32)                 CPU             CPU
    Mac (Apple Silicon)    그래픽카드 (MPS, float32)     그래픽카드      CPU
    Intel Mac              지원하지 않음

Mac 은 4단계에서 테스트 영상으로 확인했다 (SPEC.md 3장 "Mac 가속"): 받아 적기·말소리 찾기는 그래픽카드로 해도
CPU 와 글자·시간이 완전히 같고 빠르다. 단어 시간 맞추기는 그래픽카드로 하면 단어 몇 개의 시간이 조금 달라지고
빠르지도 않아서 CPU 로 둔다.

설치(8·12단계)는 plan.env_extra 로 그 컴퓨터에 맞는 실행 환경만 받는다 (Windows + NVIDIA 만 CUDA용 부품).
결과는 작업 프로세스(workers/whisperx_worker.py)에 장치 이름으로 넘기고, 작업 프로세스는 그 장치를
쓸 수 없거나 도중에 실패하면 CPU로 다시 해서 자막은 어떻게든 만든다.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from clipcaption.engine.process import hidden_window_flags

# ── NVIDIA 그래픽카드 가속을 쓰는 조건 ──
# CUDA용 torch(2.8, CUDA 12.8)와 faster-whisper(CTranslate2)가 도는 최소 조건이다. 못 미치면 CPU.
NVIDIA_MIN_COMPUTE = 7.5  # Turing(RTX 20·GTX 16) 이상. 더 오래된 그래픽카드는 CUDA 12.8용 torch 가 지원하지 않음
NVIDIA_MIN_DRIVER = (528, 33)  # CUDA 12.x 를 쓸 수 있는 Windows 드라이버 (NVIDIA '부 버전 호환' 기준)
NVIDIA_MIN_MEMORY_MB = 6000  # large-v3(float16) 약 3GB + 묶어서 받아 적기 + 단어 정렬 모델
# 그래픽카드 메모리에 따라 한 번에 받아 적는 말소리 묶음 수 (메모리가 모자라 멈추지 않게)
NVIDIA_BATCH_BY_MEMORY = ((12000, 16), (8000, 8), (NVIDIA_MIN_MEMORY_MB, 4))
CPU_BATCH_SIZE = 8
MAC_BATCH_SIZE = 8

VENDOR_IDS = {"10de": "nvidia", "1002": "amd", "1022": "amd", "8086": "intel"}
VENDOR_NAMES = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel", "apple": "Apple"}


class UnsupportedComputer(RuntimeError):
    """이 프로그램을 쓸 수 없는 컴퓨터 (Intel Mac 등). 메시지는 사용자에게 그대로 보여 줄 수 있는 문장."""


@dataclass(frozen=True)
class Gpu:
    vendor: str  # nvidia / amd / intel / apple / other
    name: str
    memory_mb: int | None = None
    driver: str | None = None  # NVIDIA 드라이버 버전 (예: "572.16")
    compute: float | None = None  # NVIDIA 연산 능력 (예: 8.9)
    index: int | None = None  # NVIDIA 그래픽카드 번호 (nvidia-smi 순서)


@dataclass(frozen=True)
class Hardware:
    os: str  # windows / mac / linux
    arch: str  # arm64 / x86_64
    cpu: str = ""
    gpus: tuple[Gpu, ...] = ()
    apple_silicon: bool = False


@dataclass(frozen=True)
class RunPlan:
    """자막 AI 를 이 컴퓨터에서 돌리는 방식"""

    key: str  # nvidia-cuda / mac-mps / cpu
    asr_device: str  # 받아 적기(faster-whisper): cuda / mps / cpu
    compute_type: str  # float16 (NVIDIA) / float32 (그 밖 — 정확도 우선, int8 안 씀)
    vad_device: str  # 말소리 찾기(pyannote): cuda / mps / cpu
    align_device: str  # 단어 시간 맞추기(wav2vec2): cuda / cpu
    batch_size: int
    accelerated: bool
    label: str  # 화면 문구: "그래픽카드 가속 (Apple M5)" / "CPU로 실행 — 느릴 수 있음"
    device_index: int = 0  # NVIDIA 그래픽카드 번호
    env_extra: str | None = None  # 자막 AI 환경을 설치할 때 고를 부품 묶음 (env_definitions/whisperx: "cuda")
    note: str = ""  # CPU 로 도는 이유 등 덧붙일 안내 (없으면 "")
    gpu: Gpu | None = None
    # 화자 구분(pyannote): NVIDIA 는 cuda, Mac 은 mps (MAC_DIARIZE_DEVICE), 그 밖은 cpu
    diarize_device: str = "cpu"

    def job_fields(self) -> dict:
        """작업 프로세스 요청에 넣을 값 (workers/whisperx_worker.py 가 읽는다)"""
        return {
            "device": self.asr_device,
            "device_index": self.device_index,
            "compute_type": self.compute_type,
            "vad_device": self.vad_device,
            "align_device": self.align_device,
            "diarize_device": self.diarize_device,
            "batch_size": self.batch_size,
        }


SLOW_NOTE = "이 컴퓨터에서는 처리 속도가 느릴 수 있습니다."  # SPEC.md 3장: CPU 로 돌 때 안내


# ── 실행 방식 고르기 ──────────────────────────────────────────────


def _version_tuple(text: str | None) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text or ""))


def nvidia_problem(gpu: Gpu) -> str | None:
    """이 NVIDIA 그래픽카드로 가속할 수 없는 이유 (가속할 수 있으면 None)"""
    if gpu.compute is not None and gpu.compute < NVIDIA_MIN_COMPUTE:
        return f"{gpu.name}은(는) 오래된 그래픽카드라 가속을 지원하지 않습니다"
    if gpu.driver is None or _version_tuple(gpu.driver) < NVIDIA_MIN_DRIVER:
        need = ".".join(str(n) for n in NVIDIA_MIN_DRIVER)
        return f"NVIDIA 그래픽카드 드라이버가 오래되었습니다 ({need} 이상 필요) — 드라이버를 업데이트하면 가속할 수 있습니다"
    if gpu.memory_mb is not None and gpu.memory_mb < NVIDIA_MIN_MEMORY_MB:
        return f"{gpu.name}의 메모리가 {NVIDIA_MIN_MEMORY_MB // 1000}GB보다 적습니다"
    return None


def nvidia_batch_size(memory_mb: int | None) -> int:
    if memory_mb is None:
        return NVIDIA_BATCH_BY_MEMORY[-1][1]
    for minimum, batch in NVIDIA_BATCH_BY_MEMORY:
        if memory_mb >= minimum:
            return batch
    return NVIDIA_BATCH_BY_MEMORY[-1][1]


def cpu_plan(note: str = "") -> RunPlan:
    return RunPlan(
        key="cpu", asr_device="cpu", compute_type="float32", vad_device="cpu", align_device="cpu",
        batch_size=CPU_BATCH_SIZE,
        accelerated=False, label="CPU로 실행 — 느릴 수 있음", note=note,
    )


# 화자 구분을 Mac 에서 할 장치. 5단계에서 테스트 영상(8분 16초)으로 비교: 그래픽카드(mps)와 CPU 결과가 완전히 같고
# 3분 50초 → 36초 (SPEC.md 3장). 그래픽카드에서 실패하면 작업 프로세스가 CPU 로 다시 한다.
MAC_DIARIZE_DEVICE = "mps"


def mac_plan(chip: str, gpu: Gpu | None = None) -> RunPlan:
    # 받아 적기·말소리 찾기는 그래픽카드(MPS): CPU 와 결과가 완전히 같음. 단어 시간 맞추기는 CPU (위 설명)
    return RunPlan(
        key="mac-mps", asr_device="mps", compute_type="float32", vad_device="mps", align_device="cpu",
        batch_size=MAC_BATCH_SIZE, accelerated=True, label=f"그래픽카드 가속 ({chip})", gpu=gpu,
        diarize_device=MAC_DIARIZE_DEVICE,
    )


def choose_plan(hardware: Hardware) -> RunPlan:
    """컴퓨터 정보 → 실행 방식 (SPEC.md 3장 표). Intel Mac 이면 UnsupportedComputer."""
    if hardware.os == "mac":
        if not hardware.apple_silicon:
            raise UnsupportedComputer("지원하지 않는 기기입니다. 이 프로그램은 Apple Silicon(M1 이상) Mac에서만 동작합니다.")
        gpu = next((g for g in hardware.gpus if g.vendor == "apple"), None)
        chip = gpu.name if gpu else (hardware.cpu or "Apple Silicon")
        return mac_plan(chip, gpu)

    nvidia = [g for g in hardware.gpus if g.vendor == "nvidia"]
    usable = [g for g in nvidia if nvidia_problem(g) is None]
    if usable and hardware.os in ("windows", "linux"):
        best = max(usable, key=lambda g: (g.memory_mb or 0, g.compute or 0))
        return RunPlan(
            key="nvidia-cuda", asr_device="cuda", compute_type="float16", vad_device="cuda", align_device="cuda",
            batch_size=nvidia_batch_size(best.memory_mb), accelerated=True,
            label=f"그래픽카드 가속 ({best.name})", device_index=best.index or 0,
            env_extra="cuda" if hardware.os == "windows" else None, gpu=best, diarize_device="cuda",
        )
    if nvidia:
        return cpu_plan(nvidia_problem(nvidia[0]) or "")
    others = [g for g in hardware.gpus if g.vendor in ("amd", "intel")]
    if others:
        vendor = VENDOR_NAMES[others[0].vendor]
        return cpu_plan(f"{vendor} 그래픽카드에는 CPU와 같은 결과를 내는 가속 방법이 없어 CPU로 실행합니다")
    return cpu_plan()


# ── 컴퓨터 살펴보기 ──────────────────────────────────────────────
#
# 바깥 프로그램(nvidia-smi, PowerShell, sysctl)에 묻는다. 어느 것이든 없거나 실패하면 그 정보만 빼고 계속한다
# (감지에 실패해도 CPU 로는 돈다). run 인자는 자동 테스트에서 가짜 출력을 넣으려고 둔다.


def run_command(command: list[str], timeout: float = 15) -> str | None:
    """명령을 실행해 표준 출력을 돌려준다. 실패하면 None."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL, creationflags=hidden_window_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def find_nvidia_smi() -> Path | None:
    which = shutil.which("nvidia-smi")
    candidates = [Path(which)] if which else []
    if sys.platform == "win32":
        windir = Path(os.environ.get("SystemRoot", "C:/Windows"))
        program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        candidates += [windir / "System32" / "nvidia-smi.exe",
                       program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"]
    return next((p for p in candidates if p.is_file()), None)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi(output: str) -> list[Gpu]:
    """nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv,noheader,nounits"""
    gpus = []
    for line in (output or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[1]:
            continue
        memory = _number(parts[3])
        gpus.append(Gpu(
            vendor="nvidia", name=parts[1], driver=parts[2] or None,
            memory_mb=int(memory) if memory is not None else None,
            compute=_number(parts[4]) if len(parts) > 4 else None,
            index=int(parts[0]) if parts[0].isdigit() else None,
        ))
    return gpus


def detect_nvidia(run=run_command) -> list[Gpu]:
    smi = find_nvidia_smi()
    if smi is None:
        return []
    fields = "index,name,driver_version,memory.total,compute_cap"
    output = run([str(smi), f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    if output is None:  # 오래된 드라이버는 compute_cap 을 모른다
        output = run([str(smi), "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"])
    return parse_nvidia_smi(output or "")


WINDOWS_GPU_QUERY = (
    "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,PNPDeviceID,AdapterRAM "
    "| ConvertTo-Json -Compress"
)


def parse_windows_gpus(output: str) -> list[Gpu]:
    """PowerShell Win32_VideoController 결과(JSON) → 그래픽카드 목록 (제조사는 장치 ID 의 VEN_xxxx 로 판단)"""
    try:
        data = json.loads(output or "null")
    except ValueError:
        return []
    items = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
    gpus = []
    for item in items:
        name = str(item.get("Name") or "").strip()
        device_id = str(item.get("PNPDeviceID") or "")
        match = re.search(r"VEN_([0-9A-Fa-f]{4})", device_id)
        vendor = VENDOR_IDS.get(match.group(1).lower(), "other") if match else "other"
        if vendor == "other":  # 장치 ID 가 없으면 제조사 이름으로
            maker = f"{item.get('AdapterCompatibility') or ''} {name}".lower()
            vendor = next((v for v in ("nvidia", "amd", "intel") if v in maker), "other")
            if vendor == "other" and ("radeon" in maker or "advanced micro devices" in maker):
                vendor = "amd"
        ram = item.get("AdapterRAM")
        memory = int(ram) // (1024 * 1024) if isinstance(ram, (int, float)) and ram > 0 else None
        if name:
            gpus.append(Gpu(vendor=vendor, name=name, memory_mb=memory))
    return gpus


def detect_windows_gpus(run=run_command) -> list[Gpu]:
    output = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", WINDOWS_GPU_QUERY])
    return parse_windows_gpus(output or "")


def merge_gpus(nvidia: list[Gpu], listed: list[Gpu]) -> tuple[Gpu, ...]:
    """nvidia-smi 의 자세한 정보(드라이버·메모리) + 운영체제가 아는 다른 그래픽카드"""
    others = [g for g in listed if g.vendor != "nvidia"]
    if not nvidia:  # 드라이버가 없어 nvidia-smi 가 없을 때도 NVIDIA 그래픽카드가 있다는 것은 남긴다
        nvidia = [g for g in listed if g.vendor == "nvidia"]
    return tuple(nvidia + others)


def _sysctl(name: str, run=run_command) -> str:
    return (run(["sysctl", "-n", name]) or "").strip()


def detect_hardware(run=run_command) -> Hardware:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64" if machine in ("x86_64", "amd64") else machine
    if sys.platform == "darwin":
        # 앱이 Rosetta(Intel 흉내)로 돌아도 진짜 칩을 알아내려고 sysctl 에 묻는다
        apple_silicon = arch == "arm64" or _sysctl("hw.optional.arm64", run) == "1"
        cpu = _sysctl("machdep.cpu.brand_string", run)
        memory = _number(_sysctl("hw.memsize", run))
        gpus = (Gpu(vendor="apple", name=cpu or "Apple Silicon",
                    memory_mb=int(memory) // (1024 * 1024) if memory else None),) if apple_silicon else ()
        return Hardware(os="mac", arch="arm64" if apple_silicon else arch, cpu=cpu, gpus=gpus,
                        apple_silicon=apple_silicon)
    if sys.platform == "win32":
        gpus = merge_gpus(detect_nvidia(run), detect_windows_gpus(run))
        return Hardware(os="windows", arch=arch, cpu=platform.processor(), gpus=gpus)
    return Hardware(os="linux", arch=arch, cpu=platform.processor(), gpus=tuple(detect_nvidia(run)))


@lru_cache(maxsize=1)
def current_plan() -> RunPlan:
    """이 컴퓨터의 실행 방식 (한 번만 살펴보고 기억한다)"""
    return choose_plan(detect_hardware())


def forced_plan(device: str) -> RunPlan:
    """개발·시험용: 장치를 직접 정한 실행 방식 (명령줄 --device)"""
    if device == "cpu":
        return cpu_plan()
    if device == "mps":
        return mac_plan("Mac, 직접 지정")
    if device == "cuda":
        return RunPlan(key="nvidia-cuda", asr_device="cuda", compute_type="float16", vad_device="cuda",
                       align_device="cuda", batch_size=nvidia_batch_size(None), accelerated=True,
                       label="그래픽카드 가속 (NVIDIA, 직접 지정)", env_extra="cuda" if sys.platform == "win32" else None,
                       diarize_device="cuda")
    return current_plan()
