from wf_create.core.download_queue import DownloadQueue, core_ready, queued_files
from wf_create.core.install_plan import InstallState, finish_step, reuse_file
from wf_create.core.manifest import CustomNode, EngineManifest, RemoteFile, Tier
from wf_create.core.profiles import Profile

HASH = "a" * 64


def remote(file_id: str, size: int = 100, tier: Tier = Tier.CORE, profiles=frozenset(Profile)):
    return RemoteFile(
        id=file_id,
        url=f"https://example.org/{file_id}",
        size=size,
        sha256=HASH,
        license="MIT",
        target=f"ComfyUI/models/vae/{file_id}.bin",
        profiles=profiles,
        tier=tier,
    )


def make_manifest(*models: RemoteFile) -> EngineManifest:
    return EngineManifest(
        uv={"linux-x86_64": remote("uv-linux")},
        python="3.13",
        torch_index="https://example.org/whl",
        torch_packages=("torch",),
        comfyui=remote("comfyui"),
        nodes=(CustomNode("node", remote("node"), False),),
        models=models,
    )


def ids_in_order(queue: DownloadQueue) -> list[str]:
    order = []
    while (file := queue.next()) is not None:
        order.append(file.id)
        queue.done(file.id)
    return order


def test_queue_serves_core_before_extra():
    files = [
        remote("extra_a", tier=Tier.EXTRA),
        remote("core_a"),
        remote("extra_b", tier=Tier.EXTRA),
        remote("core_b"),
    ]

    assert ids_in_order(DownloadQueue(files)) == ["core_a", "core_b", "extra_a", "extra_b"]


def test_queue_next_is_none_when_empty():
    assert DownloadQueue([]).next() is None


def test_queue_next_repeats_until_the_file_is_done():
    queue = DownloadQueue([remote("a"), remote("b")])

    first = queue.next()
    again = queue.next()

    assert first is again
    assert first.id == "a"


def test_prioritize_moves_files_to_the_front_and_keeps_the_rest_in_order():
    queue = DownloadQueue([remote(name, tier=Tier.EXTRA) for name in "abcde"])

    queue.prioritize(["d", "b"])

    assert ids_in_order(queue) == ["d", "b", "a", "c", "e"]


def test_prioritize_ignores_unknown_ids():
    queue = DownloadQueue([remote("a"), remote("b")])

    queue.prioritize(["missing", "b"])

    assert ids_in_order(queue) == ["b", "a"]


def test_prioritize_can_put_an_extra_file_before_the_core_files():
    queue = DownloadQueue([remote("core"), remote("extra", tier=Tier.EXTRA)])

    queue.prioritize(["extra"])

    assert ids_in_order(queue) == ["extra", "core"]


def test_remaining_bytes_for_selected_files():
    queue = DownloadQueue([remote("a", 10), remote("b", 20), remote("c", 40)])

    assert queue.remaining_bytes() == 70
    assert queue.remaining_bytes(["b", "c"]) == 60
    assert queue.remaining_bytes(["missing"]) == 0


def test_remaining_bytes_drops_finished_files():
    queue = DownloadQueue([remote("a", 10), remote("b", 20)])

    queue.done("a")

    assert queue.remaining_bytes() == 20
    assert queue.remaining_bytes(["a"]) == 0


def test_done_of_an_unknown_file_changes_nothing():
    queue = DownloadQueue([remote("a", 10)])

    queue.done("missing")

    assert queue.remaining_bytes() == 10


ENGINE_STEPS = frozenset(
    {"uv", "python", "venv", "torch", "comfyui", "comfyui-requirements", "node:node"}
)


def test_core_ready_needs_only_the_core_tier():
    manifest = make_manifest(remote("core_model"), remote("extra_model", tier=Tier.EXTRA))
    done = ENGINE_STEPS | {"model:core_model"}

    assert core_ready(manifest, Profile.LIGHT, done)


def test_core_ready_is_false_while_a_core_model_is_missing():
    manifest = make_manifest(remote("core_model"))

    assert not core_ready(manifest, Profile.LIGHT, ENGINE_STEPS)


def test_core_ready_is_false_while_an_engine_step_is_missing():
    manifest = make_manifest(remote("core_model"))
    done = (ENGINE_STEPS - {"torch"}) | {"model:core_model"}

    assert not core_ready(manifest, Profile.LIGHT, done)


def test_core_ready_ignores_models_of_other_profiles():
    manifest = make_manifest(remote("strong_only", profiles=frozenset({Profile.STRONG})))

    assert core_ready(manifest, Profile.LIGHT, ENGINE_STEPS)
    assert not core_ready(manifest, Profile.STRONG, ENGINE_STEPS)


def test_queued_files_lists_unfinished_models_of_the_profile_in_manifest_order():
    manifest = make_manifest(
        remote("a", tier=Tier.EXTRA),
        remote("b", tier=Tier.EXTRA, profiles=frozenset({Profile.STRONG})),
        remote("c", tier=Tier.EXTRA),
        remote("d", tier=Tier.EXTRA),
    )
    state = reuse_file(finish_step(InstallState(), "model:c"), "d", "/data/d.bin")

    files = queued_files(manifest, Profile.LIGHT, state.done)

    assert [file.id for file in files] == ["a"]
