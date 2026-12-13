# Create 3D phase 1: engine and installer implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new `wf_create` extension that checks the machine against minimum requirements, installs a private ComfyUI engine in a folder the user picks, reuses model files already on the machine, downloads the core models first and the rest in the background, keeps them updated, and starts and stops the engine with Blender.

**Pull requests:** Tasks 1 to 8 ship as the first PR (foundation: install the core set in the foreground). Tasks 9 to 13 ship as the second PR (requirements screen, folder choice, reuse of existing models, background queue, updates and removal, done criterion).

**Architecture:** Pure rules (manifest, profiles, install plan, command lines) in `core/`; operating-system work (downloads, archives, processes, `nvidia-smi`, HTTP) in the new `runtime/` layer with no `bpy` (ADR 0007); thin modal operators run the installer on a worker thread and report progress; a sidebar panel shows status.

**Tech Stack:** Python 3.13 standard library only (`tomllib`, `urllib`, `hashlib`, `zipfile`, `tarfile`, `subprocess`, `socket`, `threading`), Blender 5.2 extension API, pytest, ruff; the engine side uses `uv`, CPython 3.13, PyTorch CUDA 13 wheels and ComfyUI.

**Spec:** `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md` and `docs/decisions/0007-managed-comfyui-engine.md`.

## Global Constraints

- Code, identifiers, UI text, docs and commits in English (ADR 0005). `README.md` and `README.pt-BR.md` change together.
- Extension id `wf_create`, operators `wf_create.<action>`, classes `WF_CREATE_OT_<action>`, panels `WF_CREATE_PT_<name>`, preferences `WF_CREATE_AP_preferences`, machine-detection group `WindowManager.wf_create` (not saved in the .blend).
- `blender_version_min = "5.2.0"`; license `SPDX:GPL-3.0-or-later`; permissions `files` and `network` only.
- `core/` and `runtime/` never import `bpy`; `runtime/` may import `core/`, never the reverse.
- Every network action checks `bpy.app.online_access` in the operator before starting.
- Only URLs that download without login; every file in `engine.toml` has `url`, `size`, `sha256` (64 lowercase hex) and `license`.
- Minimum requirements (lock the install unless the user confirms): NVIDIA GPU with 8 GB, driver 580 or newer, 16 GB RAM, 40 GB free where the engine is installed (the automatic folder `%LOCALAPPDATA%\WorkFlow\Engine`; the user does not choose it), Windows 10 or 11 64-bit. Recommended: 12 GB GPU, 32 GB RAM, 100 GB free, Windows 11.
- The extension deletes only files it downloaded itself (recorded in the install state); model files found elsewhere on the machine are read in place, never copied, moved or deleted.
- Old model files are replaced only after the new ones are downloaded and verified, and only while the engine is idle.
- Profiles: Light below 10 GB VRAM, Standard from 10 to below 16 GB, Strong from 16 GB; no NVIDIA GPU found means Light with an "untested GPU" warning.
- Engine binds to `127.0.0.1` only, on a free port; it is stopped in `unregister()` and at interpreter exit.
- No comments beyond short file headers and "why" lines; type hints on every function in `core/`, `runtime/`, `services/`.
- Before pinning any version (uv, ComfyUI, custom nodes, PyTorch), check the current stable release on the web and record it in `engine.toml`.

## Review Focus

- A download cut halfway (connection drop, Blender closed) must resume from the partial file on the next install, not restart; a partial file larger than expected or with a wrong hash must be discarded and fetched again. Owned by Task 5.
- An archive entry with `..` or an absolute path must be rejected, not written outside the engine folder. Owned by Task 5.
- Blender quitting while the engine runs, or the extension being disabled, must leave no `python` process behind, including child processes. Owned by Task 7.
- Running the installer twice must skip finished steps and must not delete models the user already has. Owned by Task 6.
- `bpy.app.online_access` off, or no disk space for the profile, must cancel before any byte is written, with a clear report. Owned by Task 8.
- A reused model file that the user deleted or changed after it was matched must be noticed at engine start and queued for download, never passed to ComfyUI. Owned by Task 10.
- An update interrupted halfway must leave the old model in place and working. Owned by Task 12.

---

### Task 1: Scaffold the `wf_create` extension

**Files:**
- Create: `addons/wf_create/blender_manifest.toml`, `addons/wf_create/__init__.py`, `addons/wf_create/core/__init__.py`, `addons/wf_create/core/contract.py`, `addons/wf_create/runtime/__init__.py`
- Create: `tests/wf_create/conftest.py`, `tests/wf_create/test_register.py`
- Modify: `pyproject.toml` (`known-first-party` adds `wf_create`), `docs/pipeline.md` (stage 2 row becomes `wf_create`, "In progress"), `docs/decisions/README.md` (ADR 0007 row), `README.md`, `README.pt-BR.md`, `docs/architecture.md` (the `runtime/` layer row)

**Interfaces:**
- Produces: `wf_create.core.contract` with `STAGE_KEY = "wf_stage"`, `SOURCE_IMAGE_KEY = "wf_source_image"`, `STAGE = "create"`, `COLLECTION_NAME = "WF Create"`; `wf_create.register()` / `unregister()`.

- [ ] **Step 1:** Write `test_register_and_unregister_leave_no_scene_property` (after `unregister()`, `hasattr(bpy.types.Scene, "wf_create")` is false; after `register()` it is true). The existing `tests/test_manifests.py` and `tests/test_contract.py` pick up the new folder automatically.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create tests/test_manifests.py tests/test_contract.py -v`. Expected: FAIL (`wf_create` missing).
- [ ] **Step 3:** Create the files. Manifest: `name = "WorkFlow Create 3D"`, `tagline = "Stage 2: turn an image into a textured 3D model"`, `tags = ["3D View", "Import-Export"]`, `[permissions] files = "Install the local AI engine and save generated models"`, `network = "Download the AI engine and models"`. `__init__.py` registers `properties` → `operators` → `ui` like `wf_reference` (start with an empty `PropertyGroup` on `Scene.wf_create`).
- [ ] **Step 4:** Run the same command. Expected: PASS. Run `uv run python scripts/build.py wf_create`. Expected: zip in `dist/`.
- [ ] **Step 5:** Commit `feat(wf_create): scaffold the Create 3D extension`.

### Task 2: GPU profiles

**Files:**
- Create: `addons/wf_create/core/profiles.py`, `tests/wf_create/test_profiles.py`

**Interfaces:**
- Produces: `class Profile(StrEnum): LIGHT = "LIGHT"; STANDARD = "STANDARD"; STRONG = "STRONG"`; `@dataclass(frozen=True) class Gpu: name: str; vram_mib: int; driver: str`; `parse_nvidia_smi(text: str) -> list[Gpu]` for the output of `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`; `pick_profile(gpus: list[Gpu]) -> tuple[Profile, str]` returning the profile and a one-line reason.

- [ ] **Step 1:** Tests: `test_parse_nvidia_smi_reads_name_vram_and_driver` (`"NVIDIA GeForce RTX 5070, 12227, 581.57\n"` → `[Gpu("NVIDIA GeForce RTX 5070", 12227, "581.57")]`); `test_parse_nvidia_smi_ignores_blank_and_malformed_lines`; parametrized `test_pick_profile_uses_vram_thresholds` with 8192 → LIGHT, 10240 → STANDARD, 12227 → STANDARD, 16376 → STRONG, 24564 → STRONG (MiB; thresholds compare against 10 and 16 GB with a 5 % tolerance so a 16 GB card reporting 16376 MiB counts as 16); `test_pick_profile_uses_the_largest_gpu`; `test_pick_profile_without_nvidia_is_light_and_says_untested` (reason contains `"untested"`).
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_profiles.py -v`. Expected: FAIL (import error is not enough; first add an empty module so failures are on assertions).
- [ ] **Step 3:** Implement. Reasons read like `"NVIDIA GeForce RTX 5070, 12 GB: Standard"`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): pick the GPU profile from nvidia-smi`.

### Task 3: Engine manifest

**Files:**
- Create: `addons/wf_create/core/manifest.py`, `addons/wf_create/engine.toml`, `tests/wf_create/test_manifest.py`

**Interfaces:**
- Consumes: `Profile` (Task 2).
- Produces: `class Tier(StrEnum): CORE = "CORE"; EXTRA = "EXTRA"` (core is what Image, 3D and Texture need; the engine pieces are always core); `@dataclass(frozen=True) class RemoteFile: id: str; url: str; size: int; sha256: str; license: str; target: str; profiles: frozenset[Profile]; tier: Tier` (`target` is a path relative to the engine root, for example `"ComfyUI/models/checkpoints/x.safetensors"`); `@dataclass(frozen=True) class CustomNode: id: str; archive: RemoteFile; requirements: bool`; `@dataclass(frozen=True) class EngineManifest: uv: dict[str, RemoteFile]` (keys `"windows-x86_64"`, `"linux-x86_64"`)`, python: str, torch_index: str, torch_packages: tuple[str, ...], comfyui: RemoteFile, nodes: tuple[CustomNode, ...], models: tuple[RemoteFile, ...]`; `class ManifestError(ValueError)`; `load_manifest(text: str) -> EngineManifest`; `files_for(manifest: EngineManifest, profile: Profile, platform: str) -> list[RemoteFile]` (uv for the platform, ComfyUI, node archives, then models of that profile); `bytes_needed(files: list[RemoteFile], present: dict[str, int]) -> int` (sum of sizes minus bytes already present per `target`).

- [ ] **Step 1:** Tests on small inline TOML strings: `test_load_manifest_reads_every_section`; `test_load_manifest_rejects_http_urls`; `test_load_manifest_rejects_bad_sha256`; `test_load_manifest_rejects_target_outside_engine_root` (`"../x"` and `"/x"`); `test_load_manifest_rejects_unknown_profile`; `test_files_for_light_skips_standard_only_models`; `test_files_for_lists_core_tier_before_extra_tier`; `test_bytes_needed_subtracts_partial_downloads`. One test on the shipped file: `test_shipped_engine_manifest_is_valid_and_has_standard_models` (loads `addons/wf_create/engine.toml`; every URL host is in `{"github.com", "codeload.github.com", "huggingface.co"}`; Standard has at least BiRefNet and Pixal3D).
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_manifest.py -v`. Expected: FAIL on assertions.
- [ ] **Step 3:** Implement the loader with `tomllib`. Fill `engine.toml` with the engine pieces and the phase 2 models (BiRefNet, Pixal3D and the TRELLIS.2 nodes it needs). Mark BiRefNet, Pixal3D and the texture models as `CORE`, everything else as `EXTRA`. Get size and SHA-256 from the Hugging Face API (`https://huggingface.co/api/models/<repo>/tree/main?recursive=true`, field `lfs.oid`) and from GitHub archive downloads; cross-check names against the maintainer's test engine (`Documents\ComfyUI-Testes`). Pin ComfyUI and each custom node to a commit archive `https://codeload.github.com/<owner>/<repo>/zip/<sha>`. Later phases append their models.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): pinned engine manifest`.

### Task 4: Engine command lines

**Files:**
- Create: `addons/wf_create/core/engine_cli.py`, `tests/wf_create/test_engine_cli.py`

**Interfaces:**
- Consumes: `EngineManifest` (Task 3).
- Produces: `@dataclass(frozen=True) class EnginePaths: root: Path` with properties `uv`, `python_dir`, `venv`, `venv_python`, `comfyui`, `models`, `input`, `output`, `user`, `log`, `state_file`, `extra_paths_file` (Windows `Scripts/python.exe`, otherwise `bin/python`, decided by an explicit `windows: bool` field, never by the running OS); `uv_commands(paths: EnginePaths, manifest: EngineManifest) -> list[list[str]]` (python install into `python_dir`, venv, torch from `torch_index`, ComfyUI `requirements.txt`); `node_requirements_command(paths: EnginePaths, node_dir: Path) -> list[str]`; `comfy_arguments(paths: EnginePaths, port: int, extra_models: Path | None) -> list[str]` (`--listen 127.0.0.1`, `--port`, `--base-directory`, `--input-directory`, `--output-directory`, `--user-directory`, `--disable-auto-launch`, and `--extra-model-paths-config` only when `extra_models` is set); `extra_model_paths_yaml(folder: Path) -> str`.

- [ ] **Step 1:** Tests: `test_uv_commands_install_python_then_venv_then_torch_then_comfyui`; `test_uv_commands_use_the_manifest_torch_index`; `test_comfy_arguments_listen_on_loopback_only`; `test_comfy_arguments_add_extra_models_only_when_given`; `test_engine_paths_use_scripts_folder_on_windows`; `test_extra_model_paths_yaml_points_every_model_kind_at_the_folder` (checkpoints, diffusion_models, loras, text_encoders, vae).
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_engine_cli.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Every `uv` command sets `--python` to the managed interpreter and never touches Blender's Python.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): engine command lines`.

### Task 5: Resumable verified downloads and safe extraction

**Files:**
- Create: `addons/wf_create/core/downloads.py`, `addons/wf_create/runtime/fetch.py`, `tests/wf_create/test_downloads.py`, `tests/wf_create/test_fetch.py`

**Interfaces:**
- Consumes: `RemoteFile` (Task 3).
- Produces: core `class Action(StrEnum): SKIP, RESUME, RESTART`; `plan_download(final_size: int | None, partial_size: int | None, expected: int) -> tuple[Action, int]` (offset to resume from); `safe_member(name: str) -> PurePosixPath | None` (strips the first folder of an archive entry, returns `None` for `..`, absolute or drive paths). Runtime: `Progress = Callable[[int, int], None]`, `Cancelled = Callable[[], bool]`; `class DownloadError(RuntimeError)`; `class DownloadCancelled(RuntimeError)`; `download(file: RemoteFile, root: Path, progress: Progress, cancelled: Cancelled) -> Path` (writes `<target>.part`, sends `Range: bytes=<offset>-`, falls back to a restart when the server answers 200, verifies size and SHA-256, renames to `target`); `extract(archive: Path, destination: Path) -> None` (zip and tar.gz, through `safe_member`, raises `DownloadError` on an unsafe entry and writes nothing).

- [ ] **Step 1:** Core tests: `test_plan_download_skips_a_complete_file`; `test_plan_download_resumes_a_partial_file`; `test_plan_download_restarts_when_partial_is_larger_than_expected`; `test_safe_member_strips_the_top_folder`; parametrized `test_safe_member_rejects_escaping_paths` (`"a/../../x"`, `"/etc/x"`, `"a/C:/x"`). Runtime tests with a local `ThreadingHTTPServer` fixture in `tests/wf_create/conftest.py` that serves bytes generated in the test and honors `Range`: `test_download_resumes_from_a_partial_file` (server records the `Range` header; result hash matches); `test_download_restarts_when_server_ignores_range`; `test_download_rejects_wrong_hash_and_removes_the_part_file`; `test_download_stops_when_cancelled` (leaves the `.part` file for a later resume); `test_extract_rejects_path_traversal_and_writes_nothing`; `test_extract_unpacks_zip_and_tar_gz_without_top_folder`. Test URLs use `http://127.0.0.1`; the `https` rule applies to the manifest loader, not to `download`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_downloads.py tests/wf_create/test_fetch.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with `urllib.request`, 1 MiB chunks, `hashlib.sha256` over the whole file after the transfer, `os.replace` for the rename.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): resumable verified downloads`.

### Task 6: Install plan and installer

**Files:**
- Create: `addons/wf_create/core/install_plan.py`, `addons/wf_create/runtime/installer.py`, `addons/wf_create/runtime/gpu.py`, `tests/wf_create/test_install_plan.py`, `tests/wf_create/test_installer.py`

**Interfaces:**
- Consumes: Tasks 2 to 5.
- Produces: core `@dataclass(frozen=True) class Step: id: str; label: str; weight: float`; `install_steps(manifest: EngineManifest, profile: Profile, platform: str, done: frozenset[str]) -> list[Step]` (order: download uv, install Python, create venv, install PyTorch, download ComfyUI, ComfyUI requirements, each node download and requirements, each model; finished ids skipped; models already finished stay finished when the profile grows); `load_state(text: str) -> frozenset[str]`, `dump_state(done: frozenset[str]) -> str` (JSON with a `version` key). Runtime: `Runner = Callable[[list[str], Path], None]`; `install(manifest: EngineManifest, profile: Profile, paths: EnginePaths, platform: str, run: Runner, report: Callable[[float, str], None], cancelled: Cancelled) -> None` (writes the state file after every finished step); `query_gpus(run_text: Callable[[list[str]], str] | None = None) -> list[Gpu]` (returns `[]` when `nvidia-smi` is missing or fails).

- [ ] **Step 1:** Core tests: `test_install_steps_follow_the_engine_order`; `test_install_steps_skip_finished_steps`; `test_install_steps_add_only_missing_models_when_profile_grows`; `test_state_round_trips_through_json`; `test_load_state_of_unknown_version_starts_over`. Runtime tests with a fake `run` that records commands and a local HTTP server: `test_install_runs_uv_commands_in_order`; `test_install_second_run_does_nothing`; `test_install_keeps_state_of_finished_steps_after_a_failure` (fake `run` raises on the torch step; state lists the earlier steps); `test_install_never_deletes_existing_models`; `test_query_gpus_returns_empty_without_nvidia_smi`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_install_plan.py tests/wf_create/test_installer.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The default runner is `subprocess.run(command, cwd=..., check=True)` with `CREATE_NO_WINDOW` on Windows and output appended to the engine log.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): resumable engine installer`.

### Task 7: Engine session

**Files:**
- Create: `addons/wf_create/runtime/engine.py`, `tests/wf_create/test_engine.py`, `tests/wf_create/fake_engine.py` (a tiny HTTP server script used only by tests)

**Interfaces:**
- Consumes: `EnginePaths`, `comfy_arguments` (Task 4).
- Produces: `free_port() -> int`; `class EngineError(RuntimeError)`; `class EngineSession` with `__init__(self, command: Callable[[int], list[str]], cwd: Path, log: Path, startup_timeout: float = 300.0)`, `start(self, cancelled: Cancelled) -> int` (returns the port; idempotent while alive), `alive(self) -> bool` (GET `/system_stats`), `free_memory(self) -> None` (POST `/free` with `{"unload_models": true, "free_memory": true}`), `stop(self) -> None` (terminates the whole process tree: `taskkill /T /F` on Windows, process group kill elsewhere; safe to call twice), `port: int | None`.

- [ ] **Step 1:** Tests using `fake_engine.py` started through `sys.executable` (it answers `/system_stats`, records `/free` calls in a file, and spawns one child process): `test_start_waits_until_engine_answers`; `test_start_twice_reuses_the_running_engine`; `test_free_memory_posts_unload_request`; `test_stop_kills_engine_and_its_children` (child pid gone); `test_stop_twice_is_safe`; `test_start_reports_the_log_path_when_engine_exits_early`; `test_start_stops_when_cancelled`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_engine.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with `subprocess.Popen` (`start_new_session=True` on POSIX, `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` on Windows), environment without `PYTHONHOME`/`PYTHONPATH`, log file opened by the session and closed in `stop`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): engine session that starts and stops ComfyUI`.

### Task 8: Preferences, operators, panel and lifecycle

**Files:**
- Create: `addons/wf_create/preferences.py`, `addons/wf_create/properties.py`, `addons/wf_create/runtime/jobs.py`, `addons/wf_create/operators/__init__.py`, `addons/wf_create/operators/install_engine.py`, `addons/wf_create/operators/start_engine.py`, `addons/wf_create/operators/stop_engine.py`, `addons/wf_create/operators/detect_profile.py`, `addons/wf_create/ui/__init__.py`, `addons/wf_create/ui/panel.py`
- Modify: `addons/wf_create/__init__.py`
- Test: `tests/wf_create/test_jobs.py`, `tests/wf_create/test_install_engine.py`, `tests/wf_create/test_detect_profile.py`, `tests/wf_create/test_register.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `WF_CREATE_AP_preferences` with `profile_override: EnumProperty` (`AUTO`, `LIGHT`, `STANDARD`, `STRONG`; default `AUTO`) and `extra_models_folder: StringProperty(subtype="DIR_PATH")`; `WF_CREATE_PG_settings` on `WindowManager.wf_create` holding the detected `profile` and `profile_reason` for display; runtime `Report = Callable[[float, str], None]`; `class Job` (`start(work: Callable[[Report, Cancelled], None]) -> bool`, `snapshot() -> JobState`, `cancel() -> None`, `join(timeout: float) -> None`) with `JobState(running: bool, progress: float, message: str, error: str | None)`; operators `wf_create.install_engine` (modal: timer 0.25 s, Esc cancels, reports done or error), `wf_create.start_engine`, `wf_create.stop_engine`, `wf_create.detect_profile`; panel `WF_CREATE_PT_engine` in the `WorkFlow` tab.

- [ ] **Step 1:** Tests: `test_job_reports_progress_and_finishes`; `test_job_cancel_stops_the_work`; `test_job_refuses_a_second_start_while_running`; `test_install_engine_cancels_when_online_access_is_off` (patch `bpy.app.online_access` is read-only, so the operator reads it through a small `_online()` helper the test can monkeypatch; expect `RuntimeError` matching `"Allow Online Access"` and no engine folder created); `test_install_engine_cancels_when_disk_space_is_short` (monkeypatch `shutil.disk_usage`; message names the GB needed); `test_detect_profile_stores_profile_and_reason` (monkeypatch `runtime.gpu.query_gpus`); `test_unregister_stops_the_engine_and_removes_the_exit_hook`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create -v`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement. In this PR the engine root is `bpy.utils.extension_path_user(__package__, path="engine", create=True)`; Task 9 adds the folder choice. This PR installs only the `CORE` tier, in the foreground job. One `EngineSession` and one `Job` are created in `register()`, stored in a small `state` module, closed in `unregister()`, and `atexit.register(session.stop)` is paired with `atexit.unregister` (ADR 0007). The panel shows GPU and profile with reason, disk needed for the profile, install button or progress bar with Cancel, engine status with Start and Stop, and a warning row when no NVIDIA GPU was found.
- [ ] **Step 4:** Run `uv run pytest` (full suite), `uv run ruff check .`, `uv run ruff format --check .`, `uv run python scripts/build.py wf_create`. Expected: all green, zip built.
- [ ] **Step 5:** Commit `feat(wf_create): install and engine controls in the sidebar`.

### Task 9: Minimum requirements and install folder

**Files:**
- Create: `addons/wf_create/core/requirements.py`, `addons/wf_create/runtime/machine.py`, `addons/wf_create/operators/check_machine.py`, `tests/wf_create/test_requirements.py`, `tests/wf_create/test_machine.py`, `tests/wf_create/test_check_machine.py`
- Modify: `addons/wf_create/preferences.py` (`engine_folder: StringProperty(subtype="DIR_PATH")`, empty means the default), `addons/wf_create/properties.py` (`accept_below_minimum: BoolProperty`), `addons/wf_create/operators/install_engine.py`, `addons/wf_create/ui/panel.py`

**Interfaces:**
- Consumes: `Gpu` (Task 2), `query_gpus` (Task 6).
- Produces: `@dataclass(frozen=True) class Machine: gpus: tuple[Gpu, ...]; ram_mib: int; free_disk_mib: int; system: str; release: str; is_64bit: bool`; `class Level(StrEnum): OK, BELOW_RECOMMENDED, BELOW_MINIMUM`; `@dataclass(frozen=True) class Finding: item: str; found: str; minimum: str; recommended: str; level: Level`; `check(machine: Machine) -> list[Finding]` (items in this order: GPU, Driver, RAM, Disk, System, with the values in Global Constraints); `install_allowed(findings: list[Finding], accepted_warning: bool) -> bool`; runtime `describe_machine(folder: Path) -> Machine` (RAM through `GlobalMemoryStatusEx` with `ctypes` on Windows and `/proc/meminfo` on Linux; disk through `shutil.disk_usage`); `list_drives() -> list[tuple[Path, int]]` (drive root and free MiB; on Linux the root and home mounts); operator `wf_create.check_machine` storing the findings for the panel.

- [ ] **Step 1:** Tests: parametrized `test_check_marks_each_item_against_minimum_and_recommended` (8 GB GPU → `BELOW_RECOMMENDED`, 6 GB → `BELOW_MINIMUM`, driver `"575.10"` → `BELOW_MINIMUM`, 12 GB RAM → `BELOW_MINIMUM`, 39 GB free → `BELOW_MINIMUM`, macOS → `BELOW_MINIMUM`); `test_check_without_nvidia_is_below_minimum`; `test_install_allowed_only_when_all_minimums_met_or_warning_accepted`; `test_describe_machine_reads_ram_and_disk` (real machine, positive values); `test_list_drives_returns_free_space`; `test_install_engine_refuses_below_minimum_without_acceptance` (monkeypatch `describe_machine`; `RuntimeError` matching `"minimum requirements"`; nothing written); `test_install_engine_uses_the_chosen_folder`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_requirements.py tests/wf_create/test_machine.py tests/wf_create/test_check_machine.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The panel shows a requirements box (one row per finding, one icon per level), the folder field with the drives list and free space, and the "I understand it may not work" checkbox only when something is below minimum; the install button is disabled while `install_allowed` is false.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): minimum requirements and install folder`.

### Task 10: Reuse model files already on the machine

**Files:**
- Create: `addons/wf_create/core/model_match.py`, `addons/wf_create/runtime/discover.py`, `tests/wf_create/test_model_match.py`, `tests/wf_create/test_discover.py`
- Modify: `addons/wf_create/core/engine_cli.py` (`extra_model_paths_yaml` takes the reused files), `addons/wf_create/preferences.py` (a collection of extra model folders), `addons/wf_create/runtime/installer.py`, `addons/wf_create/runtime/engine.py`

**Interfaces:**
- Consumes: `RemoteFile` (Task 3), `EnginePaths` (Task 4).
- Produces: core `@dataclass(frozen=True) class Found: path: Path; size: int; mtime_ns: int`; `candidates(wanted: list[RemoteFile], found: list[Found]) -> dict[str, list[Found]]` (same file name and size); `model_kind(target: str) -> str` (the folder under `ComfyUI/models/`, for example `"diffusion_models"`); `extra_model_paths_yaml(reused: dict[str, Path], targets: dict[str, str]) -> str` (one section; each kind lists the parent folders of the reused files of that kind). Runtime: `known_roots(home: Path, appdata: Path | None) -> list[Path]` (ComfyUI Desktop `installations.json` base folders, legacy `ComfyUI/config.json` base path, `Documents/ComfyUI`, `ComfyUI_windows_portable/ComfyUI` under home and drive roots, each only when it exists); `scan(roots: list[Path], wanted: list[RemoteFile], cache: Path, cancelled: Cancelled) -> dict[str, Path]` (walks `models/` folders, hashes only candidates, caches SHA-256 by path, size and mtime in a JSON file); `still_valid(reused: dict[str, Path], cache: Path) -> dict[str, Path]` (drops files that are gone or whose size or mtime changed).

- [ ] **Step 1:** Tests: `test_candidates_match_name_and_size_only`; `test_model_kind_reads_the_models_subfolder`; `test_extra_model_paths_yaml_lists_parent_folders_per_kind`; `test_known_roots_reads_comfy_desktop_installations` (fake `installations.json` in `tmp_path`); `test_scan_accepts_matching_hash_and_rejects_same_name_different_hash`; `test_scan_uses_the_cache_and_does_not_rehash`; `test_still_valid_drops_deleted_and_modified_files`; `test_install_skips_downloads_for_reused_files_and_never_writes_to_them` (files made read-only in `tmp_path`); `test_engine_start_requeues_a_reused_file_that_disappeared`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_model_match.py tests/wf_create/test_discover.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Reused files are recorded in the install state as `reused`, separate from `downloaded`, so removal and updates never touch them.
- [ ] **Step 4:** Run again plus `tests/wf_create/test_installer.py tests/wf_create/test_engine.py`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): reuse model files already on the machine`.

### Task 11: Background download queue

**Files:**
- Create: `addons/wf_create/core/download_queue.py`, `addons/wf_create/runtime/background.py`, `tests/wf_create/test_download_queue.py`, `tests/wf_create/test_background.py`
- Modify: `addons/wf_create/__init__.py` (resume the queue on register when the install is unfinished and online access is on), `addons/wf_create/operators/install_engine.py`, `addons/wf_create/ui/panel.py`

**Interfaces:**
- Consumes: `download` (Task 5), install state (Task 6), reused files (Task 10).
- Produces: core `class DownloadQueue` with `__init__(self, files: list[RemoteFile])` (core tier first, then extra, manifest order inside each), `next(self) -> RemoteFile | None`, `prioritize(self, ids: list[str]) -> None` (moves those to the front, keeps the rest in order), `done(self, file_id: str) -> None`, `remaining_bytes(self, ids: list[str] | None = None) -> int`; `core_ready(manifest: EngineManifest, profile: Profile, done: frozenset[str]) -> bool`. Runtime `class BackgroundDownloads` (`start(self) -> bool`, `prioritize(self, ids: list[str]) -> None`, `snapshot(self) -> QueueState`, `stop(self) -> None`) with `QueueState(running: bool, current: str | None, done_bytes: int, total_bytes: int, error: str | None)`; one download at a time on its own thread, separate from the generation job. Later phases call `prioritize` when a card is wired to a missing model.

- [ ] **Step 1:** Tests: `test_queue_serves_core_before_extra`; `test_prioritize_moves_files_to_the_front_and_keeps_the_rest_in_order`; `test_remaining_bytes_for_selected_files`; `test_core_ready_needs_only_the_core_tier`; `test_background_downloads_continue_until_the_queue_is_empty` (local HTTP server); `test_background_downloads_follow_a_priority_change`; `test_background_downloads_stop_leaves_part_files_for_resume`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_download_queue.py tests/wf_create/test_background.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The install operator now finishes when the core tier is ready and hands the extra tier to `BackgroundDownloads`; the panel shows "Downloading in the background: N GB left". `unregister()` calls `stop()`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat(wf_create): core models first, the rest in the background`.

### Task 12: Updates and removal

**Files:**
- Create: `addons/wf_create/core/updates.py`, `addons/wf_create/operators/remove_engine.py`, `tests/wf_create/test_updates.py`, `tests/wf_create/test_remove_engine.py`
- Modify: `addons/wf_create/runtime/background.py`, `addons/wf_create/core/install_plan.py` (the state keeps the SHA-256 of each downloaded file)

**Interfaces:**
- Consumes: install state (Task 6), `DownloadQueue` and `BackgroundDownloads` (Task 11), `EngineSession` (Task 7).
- Produces: `@dataclass(frozen=True) class UpdatePlan: download: tuple[RemoteFile, ...]; delete_after: tuple[str, ...]` (targets to delete once the matching download is verified); `plan_update(manifest: EngineManifest, profile: Profile, downloaded: dict[str, str], reused: dict[str, Path]) -> UpdatePlan` (`downloaded` maps target to SHA-256); `owned_paths(downloaded: dict[str, str], root: Path) -> list[Path]`; operator `wf_create.remove_engine` (`invoke_confirm`; stops the engine and the background queue, deletes only owned paths and the engine's own folders, never reused files nor other files in the chosen folder).

- [ ] **Step 1:** Tests: `test_plan_update_downloads_changed_files_and_deletes_old_ones_after`; `test_plan_update_never_deletes_reused_files`; `test_plan_update_with_no_changes_is_empty`; `test_update_waits_until_engine_is_idle_before_replacing`; `test_interrupted_update_keeps_the_old_file` (new download fails its hash; old target still there and listed in state); `test_remove_engine_deletes_only_owned_files` (a reused file and an unrelated file in the folder survive); `test_remove_engine_stops_engine_and_downloads_first`.
- [ ] **Step 2:** Run `uv run pytest tests/wf_create/test_updates.py tests/wf_create/test_remove_engine.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. On register, after a complete install, compare the shipped manifest with the state and hand the plan to the background queue. A new file downloads as `<target>.new`, is verified, then replaces the old one with `os.replace` while the engine is idle (no prompt running).
- [ ] **Step 4:** Run again, then the full suite, ruff and the build. Expected: all green.
- [ ] **Step 5:** Commit `feat(wf_create): background updates and engine removal`.

### Task 13: Done criterion on the maintainer's PC

**Files:**
- Modify: `docs/pipeline.md` (status), `docs/guides/getting-started.md` (how to install the engine)

- [ ] **Step 1:** Install the built zip in Blender 5.2 on the maintainer's PC (RTX 5070, Windows), with the engine folder empty. Check that the requirements box shows every item as OK and that the drives list shows free space. Add `Documents\ComfyUI-Testes` as a model folder and confirm the files it already has are reused, not downloaded.
- [ ] **Step 2:** Run Detect profile. Expected: "NVIDIA GeForce RTX 5070, 12 GB: Standard".
- [ ] **Step 3:** Run Install engine; after some models start, close Blender. Reopen and install again. Expected: finished steps are skipped and the interrupted model resumes (log shows a `Range` request). Confirm the stage unlocks when the core tier is done while the rest keeps downloading.
- [ ] **Step 4:** Start the engine, confirm `/system_stats` answers, quit Blender. Expected: no `python.exe` from the engine folder left in Task Manager.
- [ ] **Step 5:** Record times, disk used and any problem in the PR description; update the docs; commit `docs: phase 1 install guide`.
