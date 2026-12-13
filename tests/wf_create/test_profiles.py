import pytest

from wf_create.core.profiles import Gpu, Profile, parse_nvidia_smi, pick_profile


def test_parse_nvidia_smi_reads_name_vram_and_driver():
    text = "NVIDIA GeForce RTX 5070, 12227, 581.57\n"

    gpus = parse_nvidia_smi(text)

    assert gpus == [Gpu("NVIDIA GeForce RTX 5070", 12227, "581.57")]


def test_parse_nvidia_smi_ignores_blank_and_malformed_lines():
    text = "\nnot a gpu line\nNVIDIA A, notanumber, 580.1\nNVIDIA B, 8192, 580.2\n  \n"

    gpus = parse_nvidia_smi(text)

    assert gpus == [Gpu("NVIDIA B", 8192, "580.2")]


@pytest.mark.parametrize(
    ("vram_mib", "expected"),
    [
        (8192, Profile.LIGHT),
        (10240, Profile.STANDARD),
        (12227, Profile.STANDARD),
        (16376, Profile.STRONG),
        (24564, Profile.STRONG),
    ],
)
def test_pick_profile_uses_vram_thresholds(vram_mib, expected):
    gpus = [Gpu("NVIDIA GeForce RTX", vram_mib, "581.57")]

    profile, _ = pick_profile(gpus)

    assert profile is expected


def test_pick_profile_reason_names_the_gpu_and_rounded_gigabytes():
    gpus = [Gpu("NVIDIA GeForce RTX 5070", 12227, "581.57")]

    _, reason = pick_profile(gpus)

    assert reason == "NVIDIA GeForce RTX 5070, 12 GB: Standard"


def test_pick_profile_uses_the_largest_gpu():
    gpus = [Gpu("Small", 8192, "581.57"), Gpu("Big", 24564, "581.57")]

    profile, reason = pick_profile(gpus)

    assert profile is Profile.STRONG
    assert reason.startswith("Big")


def test_pick_profile_without_nvidia_is_light_and_says_untested():
    profile, reason = pick_profile([])

    assert profile is Profile.LIGHT
    assert "untested" in reason
