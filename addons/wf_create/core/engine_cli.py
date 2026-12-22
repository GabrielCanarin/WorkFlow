# Command lines for the private engine: uv steps and ComfyUI arguments.
from dataclasses import dataclass
from pathlib import Path

from .manifest import EngineManifest


@dataclass(frozen=True)
class EnginePaths:
    root: Path
    windows: bool = False

    @property
    def uv(self) -> Path:
        return self.root / "tools" / ("uv.exe" if self.windows else "uv")

    @property
    def python_dir(self) -> Path:
        return self.root / "python"

    @property
    def venv(self) -> Path:
        return self.root / "venv"

    @property
    def venv_python(self) -> Path:
        if self.windows:
            return self.venv / "Scripts" / "python.exe"
        return self.venv / "bin" / "python"

    @property
    def comfyui(self) -> Path:
        return self.root / "ComfyUI"

    @property
    def models(self) -> Path:
        return self.comfyui / "models"

    @property
    def input(self) -> Path:
        return self.root / "input"

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def user(self) -> Path:
        return self.root / "user"

    @property
    def log(self) -> Path:
        return self.root / "logs" / "comfyui.log"

    @property
    def state_file(self) -> Path:
        return self.root / "install_state.json"

    @property
    def hash_cache(self) -> Path:
        return self.root / "cache" / "model_hashes.json"

    @property
    def extra_paths_file(self) -> Path:
        return self.root / "extra_model_paths.yaml"


def uv_commands(paths: EnginePaths, manifest: EngineManifest) -> dict[str, list[str]]:
    uv = str(paths.uv)
    python = str(paths.venv_python)
    # The requirements step repeats the torch pins with the CUDA index, so uv keeps the CUDA
    # build instead of replacing it with a PyPI one.
    torch = [*manifest.torch_packages, "--extra-index-url", manifest.torch_index]
    return {
        "python": [
            uv,
            "python",
            "install",
            manifest.python,
            "--install-dir",
            str(paths.python_dir),
            "--no-bin",
            "--no-registry",
        ],
        "venv": [
            uv,
            "venv",
            str(paths.venv),
            "--python",
            manifest.python,
            "--managed-python",
            "--allow-existing",
        ],
        "torch": [uv, "pip", "install", "--python", python, *torch],
        "comfyui-requirements": [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "-r",
            str(paths.comfyui / "requirements.txt"),
            *torch,
        ],
    }


def uv_environment(paths: EnginePaths) -> dict[str, str]:
    return {
        "UV_PYTHON_INSTALL_DIR": str(paths.python_dir),
        "UV_CACHE_DIR": str(paths.root / "cache" / "uv"),
        "UV_NO_CONFIG": "1",
    }


def node_requirements_command(paths: EnginePaths, node_dir: Path) -> list[str]:
    return [
        str(paths.uv),
        "pip",
        "install",
        "--python",
        str(paths.venv_python),
        "-r",
        str(node_dir / "requirements.txt"),
    ]


# ComfyUI refuses uploads over 100 MB by default. A 1,000,000 face mesh passes that once it is
# painted, and only this machine can reach the engine.
_MAX_UPLOAD_MB = 2048


def comfy_arguments(paths: EnginePaths, port: int, extra_models: Path | None) -> list[str]:
    arguments = [
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--base-directory",
        str(paths.comfyui),
        "--input-directory",
        str(paths.input),
        "--output-directory",
        str(paths.output),
        "--user-directory",
        str(paths.user),
        "--max-upload-size",
        str(_MAX_UPLOAD_MB),
        "--disable-auto-launch",
    ]
    if extra_models is not None:
        arguments += ["--extra-model-paths-config", str(extra_models)]
    return arguments
