import bpy
import pytest

from wf_create.core.install_plan import EngineStatus
from wf_create.core.requirements import Finding, Level
from wf_create.runtime.background import QueueState
from wf_create.runtime.jobs import JobState
from wf_create.ui.panel import (
    Stage,
    background_text,
    create_enabled,
    install_button_text,
    install_enabled,
    level_icon,
    needs_acceptance,
    problem_lines,
    progress_text,
    shown_findings,
    stage_of,
    stage_text,
)
from wf_create.ui.retopology_panel import SHOWN, faces_text, lines_have_two_sides

GB = 1024**3


@pytest.mark.parametrize(
    ("detected", "status", "update", "running", "expected"),
    [
        (False, EngineStatus.NOT_INSTALLED, False, False, Stage.CHECKING),
        (True, EngineStatus.NOT_INSTALLED, False, False, Stage.NOT_INSTALLED),
        (True, EngineStatus.NOT_INSTALLED, False, True, Stage.INSTALLING),
        (False, EngineStatus.NOT_INSTALLED, False, True, Stage.INSTALLING),
        (True, EngineStatus.PARTIAL, False, False, Stage.PAUSED),
        (True, EngineStatus.PARTIAL, True, False, Stage.PAUSED),
        (True, EngineStatus.INSTALLED, False, False, Stage.READY),
        (True, EngineStatus.INSTALLED, True, False, Stage.UPDATE),
    ],
)
def test_stage_of_names_what_the_user_should_see(detected, status, update, running, expected):
    assert stage_of(detected, status, update, running) is expected


def test_stage_texts_are_plain_words():
    assert stage_text(Stage.CHECKING) == "Checking your computer\N{HORIZONTAL ELLIPSIS}"
    assert stage_text(Stage.NOT_INSTALLED) == "Not installed"
    assert stage_text(Stage.PAUSED) == "Paused"
    assert stage_text(Stage.READY) == "Ready"
    assert stage_text(Stage.UPDATE) == "Engine update available"


def test_install_button_names_the_download_size():
    text = install_button_text(Stage.NOT_INSTALLED, 11.6)

    assert text == "Install AI engine (about 12 GB to download)"


def test_install_button_resumes_a_paused_install_and_updates_a_ready_engine():
    assert install_button_text(Stage.PAUSED, 5.0) == "Resume"
    assert install_button_text(Stage.UPDATE, 5.0) == "Update"


@pytest.mark.parametrize("stage", [Stage.CHECKING, Stage.INSTALLING, Stage.READY])
def test_install_button_is_hidden_when_there_is_nothing_to_install(stage):
    assert install_button_text(stage, 5.0) is None


def test_progress_text_shows_the_step_and_the_percentage():
    job = JobState(running=True, progress=0.42, message="Downloading PyTorch")

    assert progress_text(job) == "Downloading PyTorch 42%"


def test_problem_lines_list_only_what_is_not_ok():
    findings = [
        Finding("GPU", "RTX 3050 6 GB", "8 GB", "12 GB", Level.BELOW_MINIMUM),
        Finding("RAM", "16 GB", "16 GB", "32 GB", Level.BELOW_RECOMMENDED),
        Finding("Disk", "200 GB", "40 GB", "100 GB", Level.OK),
    ]

    lines = problem_lines(findings)

    assert lines == [
        ("GPU: RTX 3050 6 GB (needs 8 GB)", Level.BELOW_MINIMUM),
        ("RAM: 16 GB (works better with 32 GB)", Level.BELOW_RECOMMENDED),
    ]


def test_shown_findings_once_the_install_started_leave_out_the_disk():
    ram = Finding("RAM", "16 GB", "16 GB", "32 GB", Level.BELOW_RECOMMENDED)
    disk = Finding("Disk", "20 GB free", "90 GB free", "100 GB free", Level.BELOW_MINIMUM)

    shown = {stage: shown_findings([ram, disk], stage) for stage in Stage}

    assert shown[Stage.NOT_INSTALLED] == [ram, disk]
    assert shown[Stage.PAUSED] == shown[Stage.READY] == shown[Stage.UPDATE] == [ram]


def test_problem_lines_are_empty_when_everything_is_ok():
    assert problem_lines([Finding("RAM", "32 GB", "16 GB", "32 GB", Level.OK)]) == []


def test_background_text_counts_the_gigabytes_left():
    running = QueueState(running=True, done_bytes=GB, total_bytes=3 * GB)
    paused = QueueState(running=False, done_bytes=GB, total_bytes=3 * GB)

    assert background_text(running) == "Downloading extra models in the background: 2.0 GB left"
    assert background_text(paused) == "Extra model downloads paused: 2.0 GB left"


def test_background_text_is_hidden_when_nothing_is_left():
    assert background_text(QueueState(done_bytes=GB, total_bytes=GB)) is None


def test_install_is_enabled_only_when_the_requirements_allow_it():
    ready = [Finding("RAM", "32 GB", "16 GB", "32 GB", Level.OK)]
    low = [Finding("RAM", "8 GB", "16 GB", "32 GB", Level.BELOW_MINIMUM)]

    assert install_enabled(ready, False)
    assert not install_enabled(low, False)
    assert install_enabled(low, True)
    assert not install_enabled([], False)


def test_the_acceptance_box_shows_only_when_something_is_below_minimum():
    ready = [Finding("RAM", "32 GB", "16 GB", "32 GB", Level.OK)]
    low = [Finding("RAM", "8 GB", "16 GB", "32 GB", Level.BELOW_MINIMUM)]

    assert not needs_acceptance(ready)
    assert needs_acceptance(low)


def test_level_icons_differ_for_each_level():
    icons = {level_icon(level) for level in Level}

    assert len(icons) == 3


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (EngineStatus.INSTALLED, True),
        (EngineStatus.PARTIAL, False),
        (EngineStatus.NOT_INSTALLED, False),
    ],
)
def test_create_button_is_enabled_only_when_the_engine_is_installed(status, expected):
    assert create_enabled(status) is expected


@pytest.mark.blender
def test_the_tabs_with_something_on_the_model_have_an_eye(clean_scene, registered):
    view = bpy.context.window_manager.wf_create
    tabs = [item.identifier for item in view.bl_rna.properties["retopology_tab"].enum_items]

    assert tabs == ["SETTINGS", *SHOWN]
    assert all(getattr(view, shown) for shown in SHOWN.values())


@pytest.mark.blender
def test_faces_text_shows_the_quads_only_of_the_mesh_that_made_them(clean_scene, registered):
    source, result = (bpy.data.objects.new(name, square(name)) for name in ("Flag", "Quads"))
    source.wf_create_retopology.result = result
    result.wf_create_retopology.source = source
    copy = source.copy()

    assert faces_text(source) == "1 → 1 quads"
    assert faces_text(copy) == "1 faces"


def square(name: str) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    return mesh


@pytest.mark.blender
@pytest.mark.usefixtures("clean_scene", "registered")
@pytest.mark.parametrize(
    ("mirror", "line", "expected"),
    [(True, None, True), (False, None, False), (False, False, False), (False, True, True)],
)
@pytest.mark.parametrize("cuts", [True, False])
def test_the_mirror_button_of_a_tool_is_in_reach_while_one_of_its_lines_has_two_sides(
    cuts, mirror, line, expected
):
    bpy.ops.mesh.primitive_cube_add()
    settings = bpy.context.object.wf_create_retopology
    settings.mirror = (mirror, False, False)
    if line is not None:
        drawn = settings.lines.add()
        drawn.mirror, drawn.cut = (line, False, False), cuts

    assert lines_have_two_sides(settings, cuts=cuts) is expected
    assert lines_have_two_sides(settings, cuts=not cuts) is mirror
