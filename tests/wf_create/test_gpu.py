import pytest

from wf_create.runtime.gpu import query_gpus


def test_query_gpus_returns_empty_without_nvidia_smi(monkeypatch):
    monkeypatch.setenv("PATH", "")

    assert query_gpus() == []


def test_query_gpus_parses_the_query_output():
    seen: list[list[str]] = []

    def run_text(command: list[str]) -> str:
        seen.append(command)
        return "NVIDIA GeForce RTX 4090, 24564, 581.15\n"

    gpus = query_gpus(run_text)

    assert [(gpu.name, gpu.vram_mib, gpu.driver) for gpu in gpus] == [
        ("NVIDIA GeForce RTX 4090", 24564, "581.15")
    ]
    assert seen[0][0] == "nvidia-smi"


@pytest.mark.parametrize("error", [FileNotFoundError(), TimeoutError(), OSError("x")])
def test_query_gpus_returns_empty_when_the_query_fails(error):
    def run_text(command: list[str]) -> str:
        raise error

    assert query_gpus(run_text) == []
