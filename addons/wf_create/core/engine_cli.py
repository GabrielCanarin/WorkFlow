# Command lines for the private engine: uv steps, ComfyUI arguments and the model-folder YAML.
from dataclasses import dataclass
from pathlib import Path, PurePath

from .manifest import EngineManifest

MODEL_KINDS = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "text_encoders",
    "vae",
    "clip_vision",
    "background_removal",
    "geometry_estimation",
)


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
    def extra_paths_file(self) -> Path:
        return self.root / "extra_model_paths.yaml"


def uv_commands(paths: EnginePaths, manifest: EngineManifest) -> list[list[str]]:
    uv = str(paths.uv)
    python = str(paths.venv_python)
    # The requirements step repeats the torch pins with the CUDA index, so uv keeps the CUDA
    # build instead of replacing it with a PyPI one.
    torch = [*manifest.torch_packages, "--extra-index-url", manifest.torch_index]
    return [
        [
            uv,
            "python",
            "install",
            manifest.python,
            "--install-dir",
            str(paths.python_dir),
            "--no-bin",
            "--no-registry",
        ],
        [
            uv,
            "venv",
            str(paths.venv),
            "--python",
            manifest.python,
            "--managed-python",
            "--allow-existing",
        ],
        [uv, "pip", "install", "--python", python, *torch],
        [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "-r",
            str(paths.comfyui / "requirements.txt"),
            *torch,
        ],
    ]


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
        "--disable-auto-launch",
    ]
    if extra_models is not None:
        arguments += ["--extra-model-paths-config", str(extra_models)]
    return arguments


def extra_model_paths_yaml(folder: PurePath) -> str:
    base = folder.as_posix()
    lines = ["wf_create_reuse:", f"    base_path: {_quote(base)}"]
    lines += [f"    {kind}: {_quote(f'{base}/{kind}')}" for kind in MODEL_KINDS]
    return "\n".join(lines) + "\n"


def _quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
