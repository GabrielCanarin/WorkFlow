# Runs the Parts card on the engine: the loop in part_agent decides what to draw and ask, and the
# tools here turn each step into a small graph. Every picture a step needs is uploaded once.
from collections.abc import Sequence
from pathlib import Path

from ..core.part_prompts import Suggestion, parse_suggestion
from ..core.parts_graph import (
    ImageGraph,
    PartsRequest,
    Question,
    SuggestGraph,
    ask_graph,
    edit_graph,
    finish_graph,
    frame_graph,
    part_slug,
)
from .comfy import ComfyClient
from .files import Cancelled
from .generation import GenerationCancelled, output_files, run_graph, text_output
from .jobs import Report
from .part_agent import Drawer

DRAFT_FOLDER = "drafts/"


class EngineTools:
    def __init__(  # noqa: PLR0913, PLR0917 - one run's context plus the engine's knobs
        self,
        client: ComfyClient,
        image: Path,
        base_body: Path,
        output_root: Path,
        prefix: str,
        cancelled: Cancelled,
        knobs: dict,
    ) -> None:
        self.client = client
        self.image = image
        self.base_body = base_body
        self.output_root = output_root
        self.prefix = prefix
        self.cancelled = cancelled
        self.knobs = knobs
        self.message = "Working"
        self._uploaded: dict[Path, str] = {}
        self._reference: Path | None = None
        self._edits = 0

    def reference(self) -> Path:
        if self._reference is None:
            graph = frame_graph(f"{self.prefix}{DRAFT_FOLDER}")
            (self._reference,) = self._images(graph, [self.image], "framed subject")
        return self._reference

    def mannequin(self) -> Path:
        return self.base_body

    def edit(
        self, image: Path, prompt: str, count: int, seed: int, second: Path | None = None
    ) -> list[Path]:
        self._edits += 1
        prefix = f"{self.prefix}{DRAFT_FOLDER}edit_{self._edits}"
        graph = edit_graph(prompt, count, seed, prefix, self.message, second=second is not None)
        return self._images(graph, [image] if second is None else [image, second], "drawing")

    def ask(self, image: Path, questions: Sequence[Question], *, framed: bool) -> list[str]:
        graph = ask_graph(tuple(questions), framed=framed)
        nodes = _with_image(graph.nodes, graph.image_node, self._upload(image))
        if graph.reference_node is not None:
            nodes = _with_image(nodes, graph.reference_node, self._upload(self.reference()))
        outputs = self._run(nodes, graph.weights)
        return [text_output(outputs, node) or "" for node in graph.answer_nodes]

    def finish(self, images: list[Path], name: str) -> list[Path]:
        graph = finish_graph(len(images), f"{self.prefix}{part_slug(name)}")
        return self._images(graph, images, f"{name} image")

    def _images(self, graph: ImageGraph, images: list[Path], what: str) -> list[Path]:
        nodes = graph.nodes
        for node, image in zip(graph.loads, images, strict=True):
            nodes = _with_image(nodes, node, self._upload(image))
        outputs = self._run(nodes, graph.weights)
        return [
            path
            for node in graph.saves
            for path in output_files(outputs, node, ("images",), what, self.output_root)
        ]

    def _run(self, nodes: dict[str, dict], weights: dict[str, tuple[float, str]]) -> dict:
        return run_graph(
            self.client, nodes, weights, lambda f, m: None, self.cancelled, **self.knobs
        )

    def _upload(self, path: Path) -> str:
        if path not in self._uploaded:
            self._uploaded[path] = self.client.upload_image(path)
        return self._uploaded[path]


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
    knobs = {"timeout": timeout, "poll_seconds": poll_seconds}
    tools = EngineTools(client, image, base_body, output_root, request.prefix, cancelled, knobs)
    total = len(request.parts)
    report(0.0, "Reading the image")
    drawer = Drawer(tools, request.subject, request.known, request.seed)
    results = []
    for index, name in enumerate(request.parts):
        part = name.strip()

        def step(message: str, index: int = index) -> None:
            _check(cancelled)
            tools.message = message
            report(index / total, message)

        drawn = drawer.draw(part, index, request.variations, step)
        step(f"Framing the {part}")
        results.append(tools.finish(drawn, part))
    report(1.0, "Done")
    return results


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


def _with_image(nodes: dict[str, dict], node_id: str, name: str) -> dict[str, dict]:
    node = nodes[node_id]
    return nodes | {node_id: {**node, "inputs": {**node["inputs"], "image": name}}}


def _load_node(nodes: dict[str, dict]) -> str:
    return next(node_id for node_id, node in nodes.items() if node["class_type"] == "LoadImage")


def _check(cancelled: Cancelled) -> None:
    if cancelled():
        raise GenerationCancelled("Generation cancelled.")
