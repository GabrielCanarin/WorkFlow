# Runs the Parts card on the engine: the loop in part_agent decides what to draw and ask, and the
# tools here turn each batch into one graph. Every picture is uploaded once.
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from ..core.cut_graph import (
    CutSpec,
    OutlineSaves,
    cover_graph,
    cut_graph,
    locate_graph,
    sharp_region,
)
from ..core.cutout import (
    crossed,
    find_spot,
    in_shadow,
    mostly_hidden,
    own_pixels,
    pick_outline,
    redrawn,
    slits,
)
from ..core.masks import Mask, mask_png, read_brightness, read_mask
from ..core.part_prompts import Suggestion, parse_suggestion
from ..core.parts_graph import (
    PART_SIZE,
    EditSpec,
    ImageGraph,
    PartsRequest,
    SuggestGraph,
    ask_graph,
    edit_graph,
    finish_graph,
    frame_graph,
    part_slug,
)
from ..core.zoom import Region
from .comfy import ComfyClient
from .files import Cancelled
from .generation import (
    GenerationError,
    check_cancel,
    filled,
    output_file,
    output_files,
    run_graph,
    text_output,
)
from .jobs import Report
from .part_agent import Drawer
from .part_work import Ask, Cut, Cutout, Edit, Found, Own, part_key, run_tasks

DRAFT_FOLDER = "drafts/"


class EngineTools:
    def __init__(  # noqa: PLR0913, PLR0917 - one run's context plus the engine's knobs
        self,
        client: ComfyClient,
        image: Path,
        output_root: Path,
        prefix: str,
        cancelled: Cancelled,
        knobs: dict,
    ) -> None:
        self.client = client
        self.image = image
        self.output_root = output_root
        self.prefix = prefix
        self.cancelled = cancelled
        self.knobs = knobs
        # Where the running graph's own progress goes: the run's bar between two marks.
        self.report: Report = lambda fraction, message: None
        self._uploaded: dict[Path, str] = {}
        self._frames: tuple[Path, Path] | None = None
        self._edits = 0
        self._cuts = 0

    def reference(self) -> Path:
        return self._framed()[0]

    def _framed(self) -> tuple[Path, Path]:
        # The framed subject and its sharper copy, which the close-ups are cut from.
        if self._frames is None:
            graph = frame_graph(f"{self.prefix}{DRAFT_FOLDER}")
            (reference,), (sharp,) = self._images(graph, [[self.image]], "framed subject")
            self._frames = reference, sharp
        return self._frames

    def edit(self, edits: Sequence[Edit]) -> list[list[Path]]:
        specs = []
        images = []
        for edit in edits:
            self._edits += 1
            prefix = f"{self.prefix}{DRAFT_FOLDER}edit_{self._edits}"
            picture, region = self._close_up(edit)
            specs.append(
                EditSpec(
                    edit.prompt,
                    edit.count,
                    edit.seed,
                    prefix,
                    edit.label,
                    second=edit.second is not None,
                    size=edit.size,
                    region=region,
                    lock=edit.lock is not None,
                    denoise=edit.denoise,
                    own=edit.own is not None,
                )
            )
            own = (edit.own.picture, edit.own.mask) if edit.own is not None else ()
            loads = (picture, edit.second, edit.lock, *own)
            images.append([image for image in loads if image is not None])
        return self._images(edit_graph(specs), images, "drawing")

    def _close_up(self, edit: Edit) -> tuple[Path, Region | None]:
        # A close-up of the framed subject is cut from its sharper copy: enlarged from the frame
        # the size of the drawings, a small part or a face reaches the editor as a blur.
        reference, sharp = self._framed()
        if edit.region is None or edit.image != reference:
            return edit.image, edit.region
        return sharp, sharp_region(edit.region)

    def locate(self, names: Sequence[str]) -> tuple[list[Found | None], Path]:
        graph = locate_graph(names, f"{self.prefix}{DRAFT_FOLDER}")
        nodes = _with_image(graph.nodes, graph.image_node, self._upload(self.reference()))
        outputs = self._run(nodes, graph.weights)
        found: list[Found | None] = []
        for one, every, small_one, small_every in graph.saves:
            best = self._mask(outputs, small_one)
            spot = find_spot(best, PART_SIZE)
            if spot is None:
                found.append(None)
                continue
            paths = self._saved(outputs, one), self._saved(outputs, every)
            found.append(Found(spot, *paths, best, self._mask(outputs, small_every)))
        return found, self._saved(outputs, graph.shell)

    def cut(self, cuts: Sequence[Cut]) -> list[Cutout | None]:
        specs = []
        for cut in cuts:
            self._cuts += 1
            prefix = f"{self.prefix}{DRAFT_FOLDER}cut_{self._cuts}"
            specs.append(CutSpec(cut.name, cut.region, len(cut.others), prefix, cut.every))
        graph = cut_graph(specs)
        nodes = _with_image(graph.nodes, graph.frame_node, self._upload(self._framed()[1]))
        for loads, cut in zip(graph.loads, cuts, strict=True):
            for node, mask in zip(loads, (cut.own, *cut.others), strict=True):
                nodes = _with_image(nodes, node, self._upload(mask))
        outputs = self._run(nodes, graph.weights)
        cutouts = [
            self._cutout(outputs, saves, close_up, cut.free)
            for saves, close_up, cut in zip(graph.saves, graph.close_ups, cuts, strict=True)
        ]
        return self._covered(cutouts, [spec.prefix for spec in specs])

    def _cutout(
        self, outputs: dict, saves: tuple[OutlineSaves, OutlineSaves], close_up: str, free: bool
    ) -> tuple[Cutout | None, Path | None]:
        # The cut-out along the outline the masks vouch for, with the pictures that lock it, and
        # the mask of its pieces in shadow, if any.
        masks = [self._mask(outputs, outline.mask) for outline in saves]
        choice = pick_outline(*masks)
        if choice is None:
            return None, None
        part, outline = masks[choice], saves[choice]
        image = self._saved(outputs, outline.picture)
        around = self._brightness(outputs, close_up)
        shaded = in_shadow(part, self._brightness(outputs, outline.small))
        again = shaded.joined(crossed(part, around))
        hidden = mostly_hidden(part)
        own = None
        if not hidden:
            kept = own_pixels(part, around, shaded)
            own = Own(self._saved(outputs, outline.own), _written(image, "kept", kept), kept)
        cutout = Cutout(
            image,
            _written(image, "lock", redrawn(part, free, again)),
            _written(image, "loose", redrawn(part, True, again)),
            hidden,
            own,
        )
        # A pixel wider, so no dark edge of the piece is left beside the white.
        cover = _written(image, "cover", shaded.grown(1)) if shaded.area else None
        return cutout, cover

    def _covered(
        self, cutouts: list[tuple[Cutout | None, Path | None]], prefixes: list[str]
    ) -> list[Cutout | None]:
        # The cut-outs with white over their pieces in shadow, all covered in one graph.
        result = [cutout for cutout, _ in cutouts]
        jobs = [
            (index, cutout.image, cover)
            for index, (cutout, cover) in enumerate(cutouts)
            if cutout is not None and cover is not None
        ]
        if not jobs:
            return result
        graph = cover_graph([f"{prefixes[index]}_covered" for index, _, _ in jobs])
        covered = self._images(graph, [[image, cover] for _, image, cover in jobs], "cut-out")
        for (index, _, _), (image,) in zip(jobs, covered, strict=True):
            result[index] = replace(result[index], image=image)
        return result

    def _saved(self, outputs: dict, node: str) -> Path:
        return output_file(outputs, node, ("images",), "part mask", self.output_root)

    def _mask(self, outputs: dict, node: str) -> Mask:
        return _parsed(self._saved(outputs, node), read_mask)

    def _brightness(self, outputs: dict, node: str) -> tuple[bytes, ...]:
        return _parsed(self._saved(outputs, node), read_brightness)

    def slits(self, image: Path, own: Own | None) -> float:
        return slits(_parsed(image, read_brightness), own.kept if own is not None else None)

    def ask(self, asks: Sequence[Ask]) -> list[list[str]]:
        graph = ask_graph([(ask.questions, ask.framed) for ask in asks])
        nodes = graph.nodes
        for node, ask in zip(graph.image_nodes, asks, strict=True):
            nodes = _with_image(nodes, node, self._upload(ask.image))
        if graph.reference_node is not None:
            nodes = _with_image(nodes, graph.reference_node, self._upload(self.reference()))
        outputs = self._run(nodes, graph.weights)
        return [
            [text_output(outputs, node) or "" for node in answers] for answers in graph.answer_nodes
        ]

    def finish(self, parts: Sequence[tuple[str, list[Path]]]) -> list[list[Path]]:
        # Every part's drawings framed in one graph; the result keeps the parts' order.
        jobs = [(len(images), f"{self.prefix}{part_slug(name)}") for name, images in parts]
        loads = [[image] for _, images in parts for image in images]
        framed = iter(self._images(finish_graph(jobs), loads, "part image"))
        return [[next(framed)[0] for _ in images] for _, images in parts]

    def _images(
        self, graph: ImageGraph, images: Sequence[Sequence[Path]], what: str
    ) -> list[list[Path]]:
        nodes = graph.nodes
        for job_nodes, job_images in zip(graph.loads, images, strict=True):
            for node, image in zip(job_nodes, job_images, strict=True):
                nodes = _with_image(nodes, node, self._upload(image))
        outputs = self._run(nodes, graph.weights)
        return [
            output_files(outputs, node, ("images",), what, self.output_root) for node in graph.saves
        ]

    def _run(self, nodes: dict[str, dict], weights: dict[str, tuple[float, str]]) -> dict:
        return run_graph(self.client, nodes, weights, self.report, self.cancelled, **self.knobs)

    def _upload(self, path: Path) -> str:
        if path not in self._uploaded:
            self._uploaded[path] = self.client.upload_image(path)
        return self._uploaded[path]


def run_parts(  # noqa: PLR0913, PLR0917 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    request: PartsRequest,
    image: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> list[list[Path]]:
    check_cancel(cancelled)
    knobs = {"timeout": timeout, "poll_seconds": poll_seconds}
    tools = EngineTools(client, image, output_root, request.prefix, cancelled, knobs)
    names = [name.strip() for name in request.parts]
    bar = _Bar(report, tools)
    bar.step(0, "Reading the image")
    drawer = Drawer(tools, request.subject, request.known, request.seed)
    bar.step(1, "Finding the parts")
    tasks = drawer.tasks(names, request.variations)
    drawn = run_tasks(tools, tasks, lambda batches, message: bar.step(batches + 1, message))
    bar.stretch(_FRAMING_START, 1.0, "Framing the parts")
    results = tools.finish(
        [(name, drawn[part_key(name, index)]) for index, name in enumerate(names)]
    )
    report(1.0, "Done")
    return results


# The parts finish together near the end, so the bar follows the batches instead: each one moves
# it part of the way that is left, and the running graph's progress fills that stretch.
_SHARE = 0.25
_FRAMING_START = 0.95


class _Bar:
    def __init__(self, report: Report, tools: EngineTools) -> None:
        self.report = report
        self.tools = tools

    def step(self, batches: int, message: str) -> None:
        left = 1 - _SHARE
        self.stretch(
            _FRAMING_START * (1 - left**batches),
            _FRAMING_START * (1 - left ** (batches + 1)),
            message,
        )

    def stretch(self, start: float, end: float, message: str) -> None:
        self.report(start, message)

        def inside(fraction: float, _: str) -> None:
            self.report(start + (end - start) * fraction, message)

        self.tools.report = inside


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
    check_cancel(cancelled)
    report(0.0, "Uploading the image")
    nodes = filled(graph.nodes, "LoadImage", "image", client.upload_image(image))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return parse_suggestion(text_output(outputs, graph.text_node))


def _parsed[T](path: Path, reader: Callable[[bytes], T]) -> T:
    try:
        return reader(path.read_bytes())
    except (OSError, ValueError) as error:
        raise GenerationError(f"Could not read the picture {path.name}: {error}") from error


def _written(image: Path, name: str, mask: Mask) -> Path:
    # A mask saved beside the picture it belongs to.
    path = image.with_name(f"{image.stem}_{name}.png")
    path.write_bytes(mask_png(mask))
    return path


def _with_image(nodes: dict[str, dict], node_id: str, name: str) -> dict[str, dict]:
    node = nodes[node_id]
    return nodes | {node_id: {**node, "inputs": {**node["inputs"], "image": name}}}
