# Runs the Parts card's graphs: the suggestion, and the parts themselves with one quick round of
# redos. Every image whose tiny copy fails the pixel checks is drawn once more with a new seed,
# and the new one replaces it only when it passes.
from dataclasses import dataclass, replace
from pathlib import Path

from ..core.part_checks import Stats, failed, read_png, stats
from ..core.part_prompts import Suggestion, parse_suggestion
from ..core.parts_graph import PartsGraph, PartsRequest, SuggestGraph, parts_graph
from .comfy import ComfyClient
from .files import Cancelled
from .generation import GenerationCancelled, output_files, run_graph, text_output
from .jobs import Report

_FIRST_SHARE = 0.8
_REDO_SEED_STEP = 1000
REDO_FOLDER = "redo/"


@dataclass(frozen=True)
class _Drawn:
    images: list[list[Path]]
    checks: list[list[Stats]]


def run_parts(  # noqa: PLR0913, PLR0917 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    request: PartsRequest,
    image: Path,
    base_body: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> list[list[Path]]:
    _check(cancelled)
    report(0.0, "Uploading the image")
    uploads = _Uploads(client, image, base_body)
    knobs = {"timeout": timeout, "poll_seconds": poll_seconds}
    first_report = _scaled(report, 0.0, _FIRST_SHARE)
    drawn = _draw(
        client, parts_graph(request), uploads, output_root, first_report, cancelled, knobs
    )
    redo = _redo_request(request, drawn.checks)
    if redo is None:
        report(1.0, "Done")
        return drawn.images
    report(_FIRST_SHARE, "Drawing the failed images again")
    again = _draw(
        client,
        parts_graph(redo),
        uploads,
        output_root,
        _scaled(report, _FIRST_SHARE, 1.0),
        cancelled,
        knobs,
    )
    return _merged(request, drawn, redo, again)


class _Uploads:
    # The mannequin is uploaded only when a graph asks for it, and only once per run.
    def __init__(self, client: ComfyClient, image: Path, base_body: Path) -> None:
        self.client = client
        self.image = client.upload_image(image)
        self.base_body_path = base_body
        self.base_body: str | None = None

    def fill(self, graph: PartsGraph) -> dict[str, dict]:
        nodes = _with_image(graph.nodes, graph.image_node, self.image)
        if graph.body_node is None:
            return nodes
        if self.base_body is None:
            self.base_body = self.client.upload_image(self.base_body_path)
        return _with_image(nodes, graph.body_node, self.base_body)


def _with_image(nodes: dict[str, dict], node_id: str, name: str) -> dict[str, dict]:
    node = nodes[node_id]
    return nodes | {node_id: {**node, "inputs": {**node["inputs"], "image": name}}}


def _draw(  # noqa: PLR0913, PLR0917 - one graph run's context
    client: ComfyClient,
    graph: PartsGraph,
    uploads: _Uploads,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    knobs: dict,
) -> _Drawn:
    outputs = run_graph(client, uploads.fill(graph), graph.weights, report, cancelled, **knobs)
    root = output_root
    images = [
        output_files(outputs, node, ("images",), f"part {index + 1}", root)
        for index, node in enumerate(graph.part_nodes)
    ]
    checks = [
        [
            stats(read_png(path))
            for path in output_files(outputs, node, ("images",), "check", output_root)
        ]
        for node in graph.check_nodes
    ]
    return _Drawn(images, checks)


def _redo_request(request: PartsRequest, checks: list[list[Stats]]) -> PartsRequest | None:
    subject = request.described
    names, counts = [], []
    for name, images in zip(request.parts, checks, strict=True):
        bad = failed(name, subject, images)
        if bad:
            names.append(name)
            counts.append(len(bad))
    if not names:
        return None
    return replace(
        request,
        parts=tuple(names),
        counts=tuple(counts),
        seed=request.seed + _REDO_SEED_STEP,
        prefix=f"{request.prefix}{REDO_FOLDER}",
        subject=subject,
    )


def _merged(
    request: PartsRequest, drawn: _Drawn, redo: PartsRequest, again: _Drawn
) -> list[list[Path]]:
    subject = request.described
    images = [list(paths) for paths in drawn.images]
    redone = dict(zip(redo.parts, zip(again.images, again.checks, strict=True), strict=True))
    for index, name in enumerate(request.parts):
        if name not in redone:
            continue
        new_images, new_checks = redone[name]
        checks = list(drawn.checks[index])
        bad = failed(name, subject, checks)
        for slot, new_image, new_check in zip(bad, new_images, new_checks, strict=False):
            trial = [*checks[:slot], new_check, *checks[slot + 1 :]]
            if slot not in failed(name, subject, trial):
                images[index][slot] = new_image
                checks = trial
    return images


def run_suggest(  # noqa: PLR0913 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    graph: SuggestGraph,
    image: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 300.0,
    poll_seconds: float = 1.0,
) -> Suggestion:
    _check(cancelled)
    report(0.0, "Uploading the image")
    nodes = _with_image(graph.nodes, _load_node(graph.nodes), client.upload_image(image))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return parse_suggestion(text_output(outputs, graph.text_node))


def _load_node(nodes: dict[str, dict]) -> str:
    return next(node_id for node_id, node in nodes.items() if node["class_type"] == "LoadImage")


def _scaled(report: Report, start: float, end: float) -> Report:
    def scaled(fraction: float, message: str) -> None:
        report(start + (end - start) * fraction, message)

    return scaled


def _check(cancelled: Cancelled) -> None:
    if cancelled():
        raise GenerationCancelled("Generation cancelled.")
