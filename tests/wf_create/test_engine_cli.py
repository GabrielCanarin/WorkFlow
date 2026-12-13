from pathlib import Path, PureWindowsPath

from wf_create.core.engine_cli import (
    EnginePaths,
    comfy_arguments,
    extra_model_paths_yaml,
    node_requirements_command,
    uv_commands,
    uv_environment,
)
from wf_create.core.manifest import load_manifest

MANIFEST = load_manifest(
    """
[engine]
python = "3.13"
torch_index = "https://example.org/whl/cu130"
torch_packages = ["torch==2.11.0", "torchvision", "torchaudio"]

[uv.linux-x86_64]
url = "https://files.pythonhosted.org/uv.whl"
size = 100
sha256 = "a" * 64
license = "MIT"
target = "downloads/uv.whl"

[comfyui]
url = "https://codeload.github.com/Comfy-Org/ComfyUI/zip/cccccccccccccccccccccccccccccccccccccccc"
size = 0
sha256 = ""
license = "GPL-3.0"
target = "downloads/ComfyUI.zip"
""".replace('"a" * 64', '"' + "a" * 64 + '"')
)


def make_paths(windows: bool = False) -> EnginePaths:
    return EnginePaths(root=Path("/engine"), windows=windows)


def test_uv_commands_install_python_then_venv_then_torch_then_comfyui() -> None:
    paths = make_paths()

    commands = uv_commands(paths, MANIFEST)

    assert [command[1:3] for command in commands] == [
        ["python", "install"],
        ["venv", str(paths.venv)],
        ["pip", "install"],
        ["pip", "install"],
    ]
    assert all(command[0] == str(paths.uv) for command in commands)
    assert str(paths.comfyui / "requirements.txt") in commands[3]


def test_uv_commands_use_the_manifest_torch_index() -> None:
    commands = uv_commands(make_paths(), MANIFEST)

    torch_command = commands[2]
    assert "https://example.org/whl/cu130" in torch_command
    assert {"torch==2.11.0", "torchvision", "torchaudio"} <= set(torch_command)


def test_uv_commands_keep_torch_pinned_when_installing_comfyui_requirements() -> None:
    commands = uv_commands(make_paths(), MANIFEST)

    requirements_command = commands[3]
    assert "https://example.org/whl/cu130" in requirements_command
    assert {"torch==2.11.0", "torchvision", "torchaudio"} <= set(requirements_command)


def test_uv_commands_target_the_managed_interpreter_only() -> None:
    paths = make_paths()

    commands = uv_commands(paths, MANIFEST)

    assert commands[0][commands[0].index("--install-dir") + 1] == str(paths.python_dir)
    for command in commands[2:]:
        assert command[command.index("--python") + 1] == str(paths.venv_python)
    assert commands[1][commands[1].index("--python") + 1] == "3.13"


def test_node_requirements_command_installs_into_the_venv() -> None:
    paths = make_paths()
    node_dir = paths.comfyui / "custom_nodes" / "node"

    command = node_requirements_command(paths, node_dir)

    assert command[command.index("--python") + 1] == str(paths.venv_python)
    assert command[-1] == str(node_dir / "requirements.txt")


def test_comfy_arguments_listen_on_loopback_only() -> None:
    paths = make_paths()

    arguments = comfy_arguments(paths, 8199, None)

    assert arguments[arguments.index("--listen") + 1] == "127.0.0.1"
    assert arguments[arguments.index("--port") + 1] == "8199"
    assert arguments[arguments.index("--base-directory") + 1] == str(paths.comfyui)
    assert arguments[arguments.index("--input-directory") + 1] == str(paths.input)
    assert arguments[arguments.index("--output-directory") + 1] == str(paths.output)
    assert arguments[arguments.index("--user-directory") + 1] == str(paths.user)
    assert "--disable-auto-launch" in arguments


def test_comfy_arguments_add_extra_models_only_when_given() -> None:
    paths = make_paths()

    without = comfy_arguments(paths, 8199, None)
    with_extra = comfy_arguments(paths, 8199, paths.extra_paths_file)

    assert "--extra-model-paths-config" not in without
    index = with_extra.index("--extra-model-paths-config")
    assert with_extra[index + 1] == str(paths.extra_paths_file)


def test_engine_paths_use_scripts_folder_on_windows() -> None:
    windows = make_paths(windows=True)
    other = make_paths(windows=False)

    assert windows.venv_python == Path("/engine/venv/Scripts/python.exe")
    assert windows.uv == Path("/engine/tools/uv.exe")
    assert other.venv_python == Path("/engine/venv/bin/python")
    assert other.uv == Path("/engine/tools/uv")


def test_engine_paths_keep_everything_under_the_root() -> None:
    paths = make_paths()

    for path in (
        paths.python_dir,
        paths.venv,
        paths.comfyui,
        paths.models,
        paths.input,
        paths.output,
        paths.user,
        paths.log,
        paths.state_file,
        paths.extra_paths_file,
    ):
        assert path.is_relative_to(paths.root)
    assert paths.models == paths.comfyui / "models"


def test_extra_model_paths_yaml_points_every_model_kind_at_the_folder() -> None:
    text = extra_model_paths_yaml(Path("/models"))

    for kind in (
        "checkpoints",
        "diffusion_models",
        "loras",
        "text_encoders",
        "vae",
        "clip_vision",
        "background_removal",
        "geometry_estimation",
    ):
        assert f'    {kind}: "/models/{kind}"\n' in text
    assert text.startswith('wf_create_reuse:\n    base_path: "/models"\n')


def test_extra_model_paths_yaml_uses_forward_slashes_for_windows_folders() -> None:
    folder = PureWindowsPath('D:\\Models\\My "Stuff"')

    text = extra_model_paths_yaml(folder)

    assert 'base_path: "D:/Models/My \\"Stuff\\""' in text
    assert "\\\\" not in text.replace('\\"', "")


def test_uv_environment_keeps_managed_pythons_inside_the_engine_folder() -> None:
    paths = make_paths()

    environment = uv_environment(paths)

    assert environment["UV_PYTHON_INSTALL_DIR"] == str(paths.python_dir)
    assert environment["UV_CACHE_DIR"] == str(paths.root / "cache" / "uv")


def test_uv_python_install_skips_shims_and_registry_entries() -> None:
    command = uv_commands(make_paths(), MANIFEST)[0]

    assert "--no-bin" in command
    assert "--no-registry" in command


def test_uv_venv_accepts_an_existing_folder() -> None:
    command = uv_commands(make_paths(), MANIFEST)[1]

    assert "--allow-existing" in command


def test_uv_environment_ignores_user_and_project_uv_config() -> None:
    environment = uv_environment(make_paths())

    assert environment["UV_NO_CONFIG"] == "1"
