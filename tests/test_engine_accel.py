"""가속 방법 감지·실행 방식 고르기 (engine/accel.py, SPEC.md 3장 표, 4단계).

그래픽카드는 컴퓨터마다 다르므로, 감지는 nvidia-smi·PowerShell·sysctl 의 출력을 흉내 내서 시험하고
이 컴퓨터(Mac / GitHub 의 Windows)에서 실제로 감지가 오류 없이 되는지도 확인한다.
"""

import json
import sys

import pytest

from clipcaption.engine import accel
from clipcaption.engine.accel import Gpu, Hardware

RTX_4070 = Gpu(vendor="nvidia", name="NVIDIA GeForce RTX 4070", memory_mb=12282, driver="572.16", compute=8.9, index=0)


def windows(*gpus):
    return Hardware(os="windows", arch="x86_64", cpu="Intel64 Family 6", gpus=tuple(gpus))


# ── 실행 방식 고르기 (SPEC.md 3장 표) ──


def test_mac_apple_silicon_uses_gpu_for_transcribing_only_where_results_match():
    """4단계 확인: 받아 적기·말소리 찾기는 그래픽카드(MPS, float32)로 해도 CPU 와 같다. 단어 시간 맞추기는 CPU."""
    hw = Hardware(os="mac", arch="arm64", cpu="Apple M5", apple_silicon=True,
                  gpus=(Gpu(vendor="apple", name="Apple M5", memory_mb=32768),))
    plan = accel.choose_plan(hw)
    assert plan.key == "mac-mps" and plan.accelerated
    assert (plan.asr_device, plan.compute_type, plan.vad_device, plan.align_device) == ("mps", "float32", "mps", "cpu")
    assert plan.env_extra is None  # Mac 은 따로 받을 그래픽카드용 부품이 없다
    assert "Apple M5" in plan.label and "가속" in plan.label


def test_intel_mac_is_not_supported():
    with pytest.raises(accel.UnsupportedComputer, match="지원하지 않는 기기"):
        accel.choose_plan(Hardware(os="mac", arch="x86_64", cpu="Intel Core i7", apple_silicon=False))


def test_windows_nvidia_uses_cuda_float16():
    plan = accel.choose_plan(windows(Gpu(vendor="intel", name="Intel UHD Graphics 770"), RTX_4070))
    assert plan.key == "nvidia-cuda" and plan.accelerated
    assert (plan.asr_device, plan.compute_type, plan.vad_device, plan.align_device) == ("cuda", "float16", "cuda", "cuda")
    assert plan.env_extra == "cuda"  # CUDA용 torch 를 받는다
    assert plan.batch_size == 16 and plan.device_index == 0
    assert "RTX 4070" in plan.label


def test_picks_the_nvidia_card_with_most_memory():
    small = Gpu(vendor="nvidia", name="RTX 3060 Ti", memory_mb=8192, driver="572.16", compute=8.6, index=0)
    big = Gpu(vendor="nvidia", name="RTX 4090", memory_mb=24564, driver="572.16", compute=8.9, index=1)
    plan = accel.choose_plan(windows(small, big))
    assert plan.device_index == 1 and "4090" in plan.label


@pytest.mark.parametrize("gpu, reason", [
    (Gpu(vendor="nvidia", name="GeForce GTX 1060", memory_mb=6144, driver="572.16", compute=6.1, index=0), "오래된 그래픽카드"),
    (Gpu(vendor="nvidia", name="GeForce RTX 2060", memory_mb=6144, driver="472.12", compute=7.5, index=0), "드라이버"),
    (Gpu(vendor="nvidia", name="GeForce GTX 1650", memory_mb=4096, driver="572.16", compute=7.5, index=0), "메모리"),
    (Gpu(vendor="nvidia", name="GeForce RTX 3060"), "드라이버"),  # 드라이버가 없어 nvidia-smi 가 없는 경우
])
def test_nvidia_that_cannot_accelerate_falls_back_to_cpu_with_reason(gpu, reason):
    plan = accel.choose_plan(windows(gpu))
    assert plan.key == "cpu" and not plan.accelerated and plan.env_extra is None
    assert reason in plan.note


@pytest.mark.parametrize("vendor, name", [("amd", "AMD Radeon RX 7800 XT"), ("intel", "Intel Arc A770")])
def test_amd_and_intel_use_cpu(vendor, name):
    """4단계 확인: whisper.cpp(AMD·Intel 가속 후보)는 CPU 결과와 글자가 달라서 쓰지 않는다 (정확도 우선)"""
    plan = accel.choose_plan(windows(Gpu(vendor=vendor, name=name, memory_mb=16384)))
    assert plan.key == "cpu" and plan.compute_type == "float32"
    assert accel.VENDOR_NAMES[vendor] in plan.note


def test_no_gpu_uses_cpu():
    plan = accel.choose_plan(windows())
    assert plan.key == "cpu" and plan.note == "" and "느릴 수 있음" in plan.label


def test_accuracy_first_never_uses_reduced_precision():
    """정확도 우선 (SPEC.md 3장): int8 같은 줄인 계산은 어느 방식에서도 쓰지 않는다"""
    hardware = [
        windows(RTX_4070), windows(), windows(Gpu(vendor="amd", name="Radeon")),
        Hardware(os="mac", arch="arm64", apple_silicon=True), Hardware(os="linux", arch="x86_64"),
    ]
    for hw in hardware:
        plan = accel.choose_plan(hw)
        assert plan.compute_type == ("float16" if plan.asr_device == "cuda" else "float32")


@pytest.mark.parametrize("memory, batch", [(24000, 16), (12000, 16), (8192, 8), (6144, 4), (None, 4)])
def test_nvidia_batch_size_follows_memory(memory, batch):
    assert accel.nvidia_batch_size(memory) == batch


def test_job_fields_for_worker():
    plan = accel.choose_plan(windows(RTX_4070))
    assert plan.job_fields() == {"device": "cuda", "device_index": 0, "compute_type": "float16",
                                 "vad_device": "cuda", "align_device": "cuda", "diarize_device": "cuda",
                                 "batch_size": 16}


def test_diarize_device_per_computer():
    """화자 구분 장치 (5단계): NVIDIA·Mac 은 그래픽카드 (Mac 은 CPU 와 결과가 같고 6배 빠름), 나머지는 CPU"""
    assert accel.choose_plan(windows(RTX_4070)).diarize_device == "cuda"
    assert accel.choose_plan(windows()).diarize_device == "cpu"
    mac = accel.choose_plan(Hardware(os="mac", arch="arm64", apple_silicon=True))
    assert mac.diarize_device == accel.MAC_DIARIZE_DEVICE == "mps"
    assert accel.forced_plan("cpu").diarize_device == "cpu"
    assert accel.forced_plan("cuda").diarize_device == "cuda"


def test_forced_plans_for_development():
    assert accel.forced_plan("cpu").asr_device == "cpu"
    assert accel.forced_plan("mps").asr_device == "mps"
    assert accel.forced_plan("cuda").asr_device == "cuda"


# ── 감지: 바깥 프로그램 출력 읽기 ──


def test_parse_nvidia_smi():
    output = "0, NVIDIA GeForce RTX 4070, 572.16, 12282, 8.9\n1, NVIDIA GeForce GTX 1050 Ti, 572.16, 4096, 6.1\n"
    gpus = accel.parse_nvidia_smi(output)
    assert gpus[0] == RTX_4070
    assert gpus[1].compute == 6.1 and gpus[1].index == 1


def test_parse_nvidia_smi_without_compute_capability():
    """오래된 드라이버의 nvidia-smi 는 compute_cap 을 모른다 → 4칸만"""
    gpus = accel.parse_nvidia_smi("0, GeForce GTX 1080, 456.71, 8192\n")
    assert gpus == [Gpu(vendor="nvidia", name="GeForce GTX 1080", memory_mb=8192, driver="456.71", index=0)]
    assert accel.parse_nvidia_smi("") == [] and accel.parse_nvidia_smi("[N/A]") == []


def test_parse_windows_gpus_by_vendor_id():
    items = [
        {"Name": "AMD Radeon RX 7800 XT", "AdapterCompatibility": "Advanced Micro Devices, Inc.",
         "PNPDeviceID": "PCI\\VEN_1002&DEV_747E&SUBSYS_0E321002", "AdapterRAM": 4293918720},
        {"Name": "Intel(R) UHD Graphics 770", "AdapterCompatibility": "Intel Corporation",
         "PNPDeviceID": "PCI\\VEN_8086&DEV_4680", "AdapterRAM": 1073741824},
        {"Name": "NVIDIA GeForce RTX 4070", "AdapterCompatibility": "NVIDIA", "PNPDeviceID": "PCI\\VEN_10DE&DEV_2786"},
        {"Name": "Microsoft Basic Display Adapter", "AdapterCompatibility": "(Standard display types)",
         "PNPDeviceID": "ROOT\\BasicDisplay\\0000"},
    ]
    gpus = accel.parse_windows_gpus(json.dumps(items))
    assert [g.vendor for g in gpus] == ["amd", "intel", "nvidia", "other"]
    assert gpus[0].memory_mb == 4095


def test_parse_windows_gpus_single_item_and_garbage():
    """그래픽카드가 하나면 PowerShell 은 목록이 아니라 하나만 준다"""
    one = {"Name": "Radeon(TM) Graphics", "AdapterCompatibility": "Advanced Micro Devices, Inc.", "PNPDeviceID": ""}
    assert [g.vendor for g in accel.parse_windows_gpus(json.dumps(one))] == ["amd"]
    assert accel.parse_windows_gpus("") == [] and accel.parse_windows_gpus("오류") == []


def test_merge_keeps_nvidia_details_and_other_cards():
    listed = [Gpu(vendor="nvidia", name="NVIDIA GeForce RTX 4070"), Gpu(vendor="intel", name="Intel UHD")]
    assert accel.merge_gpus([RTX_4070], listed) == (RTX_4070, listed[1])
    # nvidia-smi 가 없어도(드라이버 없음) NVIDIA 그래픽카드가 있다는 것은 남긴다 → '드라이버' 안내
    merged = accel.merge_gpus([], listed)
    assert merged == tuple(listed)
    assert "드라이버" in accel.choose_plan(windows(*merged)).note


def fake_runner(outputs: dict):
    """명령의 첫 몇 낱말 → 출력. 없는 명령은 실패(None)"""
    calls = []

    def run(command):
        calls.append(command)
        for key, value in outputs.items():
            if key in " ".join(str(c) for c in command):
                return value
        return None

    run.calls = calls
    return run


def test_detect_mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(accel.platform, "machine", lambda: "arm64")
    run = fake_runner({"machdep.cpu.brand_string": "Apple M5\n", "hw.memsize": "34359738368\n"})
    hw = accel.detect_hardware(run)
    assert hw.os == "mac" and hw.apple_silicon and hw.cpu == "Apple M5"
    assert hw.gpus == (Gpu(vendor="apple", name="Apple M5", memory_mb=32768),)


def test_detect_mac_under_rosetta_is_still_apple_silicon(monkeypatch):
    """앱이 Intel 흉내(Rosetta)로 돌아도 진짜 칩을 알아본다"""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(accel.platform, "machine", lambda: "x86_64")
    hw = accel.detect_hardware(fake_runner({"hw.optional.arm64": "1\n", "machdep.cpu.brand_string": "Apple M1"}))
    assert hw.apple_silicon and accel.choose_plan(hw).key == "mac-mps"


def test_detect_intel_mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(accel.platform, "machine", lambda: "x86_64")
    hw = accel.detect_hardware(fake_runner({"machdep.cpu.brand_string": "Intel(R) Core(TM) i7-9750H"}))
    assert not hw.apple_silicon
    with pytest.raises(accel.UnsupportedComputer):
        accel.choose_plan(hw)


def test_detect_windows_with_nvidia(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(accel.platform, "machine", lambda: "AMD64")
    smi = tmp_path / "nvidia-smi.exe"
    smi.write_text("")
    monkeypatch.setattr(accel, "find_nvidia_smi", lambda: smi)
    listed = [{"Name": "NVIDIA GeForce RTX 4070", "PNPDeviceID": "PCI\\VEN_10DE&DEV_2786"},
              {"Name": "Intel(R) UHD Graphics 770", "PNPDeviceID": "PCI\\VEN_8086&DEV_4680"}]
    run = fake_runner({"compute_cap": "0, NVIDIA GeForce RTX 4070, 572.16, 12282, 8.9\n",
                       "Win32_VideoController": json.dumps(listed)})
    hw = accel.detect_hardware(run)
    assert hw.os == "windows" and hw.arch == "x86_64"
    assert hw.gpus[0] == RTX_4070 and hw.gpus[1].vendor == "intel"
    assert accel.choose_plan(hw).key == "nvidia-cuda"


def test_detect_windows_old_nvidia_driver_without_compute_cap(monkeypatch, tmp_path):
    """compute_cap 을 모르는 nvidia-smi → 4칸으로 다시 묻는다"""
    monkeypatch.setattr(sys, "platform", "win32")
    smi = tmp_path / "nvidia-smi.exe"
    smi.write_text("")
    monkeypatch.setattr(accel, "find_nvidia_smi", lambda: smi)
    run = fake_runner({"memory.total --format": "0, GeForce GTX 1080, 456.71, 8192\n"})
    hw = accel.detect_hardware(run)
    assert hw.gpus[0].driver == "456.71" and hw.gpus[0].compute is None
    assert "드라이버" in accel.choose_plan(hw).note


def test_detect_windows_when_every_command_fails(monkeypatch):
    """감지에 실패해도 CPU 로는 돈다"""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(accel, "find_nvidia_smi", lambda: None)
    hw = accel.detect_hardware(lambda command: None)
    assert hw.gpus == () and accel.choose_plan(hw).key == "cpu"


def test_detects_this_computer_without_error():
    """이 컴퓨터(개발용 Mac / GitHub 의 Windows)에서 실제로 감지해 본다"""
    hw = accel.detect_hardware()
    plan = accel.choose_plan(hw)
    assert plan.label
    if sys.platform == "darwin" and hw.apple_silicon:
        assert plan.key == "mac-mps" and hw.cpu.startswith("Apple")
    if sys.platform == "win32":
        assert hw.os == "windows"
