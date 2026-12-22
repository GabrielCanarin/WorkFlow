import itertools
import re

import pytest
from fake_comfy import PROMPT_ID, event
from png_files import centered, mask_bytes, packed, png_bytes

from wf_create.core.masks import read_mask
from wf_create.core.part_prompts import (
    Kind,
    Subject,
    complete_prompt,
    mend_prompt,
    product_prompt,
)
from wf_create.core.parts_graph import PartsRequest, suggest_graph
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import GenerationCancelled, GenerationError
from wf_create.runtime.part_agent import MEND_DENOISE
from wf_create.runtime.part_work import Own
from wf_create.runtime.parts import DRAFT_FOLDER, EngineTools, run_parts, run_suggest

WITCH = Subject("witch", Kind.PERSON)
GOOD = png_bytes(16, 16, centered())
MASK = mask_bytes(16, 16, centered())
NOTHING = mask_bytes(16, 16)


@pytest.fixture
def files(tmp_path):
    image = tmp_path / "witch.png"
    image.write_bytes(GOOD)
    return image


# The questions a good drawing answers with YES: whether the part is there, in its own colors.
_RIGHT_WHEN_YES = ("Does this picture show a", "same colors")


class Engine:
    # Answers each queued graph: one file per image a SaveImage would write, one answer per
    # question by the first rule whose words the question holds (by default, the one that passes).
    # SAM marks only the part names in found.
    def __init__(  # noqa: PLR0913 - what the fake engine answers, finds and cuts
        self,
        fake_comfy,
        answers: dict[str, str] | None = None,
        found: set[str] = frozenset(),
        *,
        cut: bytes = MASK,
        small: bytes = GOOD,
        close_up: bytes = GOOD,
    ) -> None:
        self.fake_comfy = fake_comfy
        self.answers = answers or {}
        self.found = set(found)
        # The outline of every cut-out, and the cut-out at the outline's size.
        self.cut = cut
        self.small = small
        # What the cut-outs were cut from, at the same size.
        self.close_up = close_up
        self.numbers = itertools.count()
        fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]
        fake_comfy.respond = self.respond

    def respond(self, nodes: dict[str, dict]) -> dict:
        outputs = {}
        for node_id, node in nodes.items():
            if node["class_type"] == "SaveImage":
                prefix = node["inputs"]["filename_prefix"]
                folder, _, name = prefix.rpartition("/")
                count = self._batch(nodes, node)
                outputs[node_id] = {
                    "images": [
                        self.fake_comfy.write_output(
                            f"{name}_{next(self.numbers)}.png", self._picture(nodes, node), folder
                        )
                        for _ in range(count)
                    ]
                }
            elif node["class_type"] == "PreviewAny":
                question = nodes[node["inputs"]["source"][0]]["inputs"]["prompt"]
                answer = next((a for words, a in self.answers.items() if words in question), None)
                if answer is None:
                    right = any(words in question for words in _RIGHT_WHEN_YES)
                    answer = "YES" if right else "NO"
                outputs[node_id] = {"text": [answer]}
        return {"outputs": outputs, "status": {"status_str": "success", "completed": True}}

    def _picture(self, nodes: dict[str, dict], save: dict) -> bytes:
        # A mask over the picture shows a part only when SAM finds its name; a cut-out's own
        # mask always does.
        prefix = save["inputs"]["filename_prefix"]
        if "find_" in prefix:
            return MASK if _searched(nodes, save) in self.found else NOTHING
        if prefix.endswith("_small"):
            return self.small
        if prefix.endswith("_close_up"):
            return self.close_up
        return self.cut if prefix.endswith("_mask") else GOOD

    @staticmethod
    def _batch(nodes: dict[str, dict], save: dict) -> int:
        # SaveImage <- VAEDecode <- KSampler <- EmptySD3LatentImage, for a drawing, or
        # <- [SetLatentNoiseMask <-] RepeatLatentBatch for a locked or a light one. The part's own
        # pixels may be pasted over it.
        decoded = nodes[save["inputs"]["images"][0]]
        if decoded["class_type"] == "ImageCompositeMasked":
            decoded = nodes[decoded["inputs"]["destination"][0]]
        if decoded["class_type"] != "VAEDecode":
            return 1
        sampler = nodes[decoded["inputs"]["samples"][0]]
        latent = nodes[sampler["inputs"]["latent_image"][0]]
        if latent["class_type"] == "SetLatentNoiseMask":
            latent = nodes[latent["inputs"]["samples"][0]]
        if latent["class_type"] == "RepeatLatentBatch":
            return latent["inputs"]["amount"]
        return latent["inputs"]["batch_size"]


def _searched(nodes: dict[str, dict], node: dict) -> str:
    # The name SAM was asked for, behind the first link of each node up from a saved mask.
    while node["class_type"] != "SAM3_Detect":
        link = next(value for value in node["inputs"].values() if isinstance(value, list))
        node = nodes[link[0]]
    return nodes[node["inputs"]["conditioning"][0]]["inputs"]["text"].partition(":")[0]


def run(fake_comfy, request, files, reports=None, cancelled=lambda: False):
    return run_parts(
        ComfyClient(fake_comfy.port),
        request,
        files,
        fake_comfy.output_root,
        (lambda f, m: reports.append((round(f, 3), m)))
        if reports is not None
        else lambda f, m: None,
        cancelled,
        poll_seconds=0.01,
    )


def loaded(graph: dict[str, dict]) -> list[str]:
    # The pictures a graph loads, by what they are: without folder or the engine's file number.
    names = [
        node["inputs"]["image"] for node in graph.values() if node["class_type"] == "LoadImage"
    ]
    return [
        re.sub(r"_\d+(_lock|_loose|_cover|_kept)?\.png$", r"\1", name.rpartition("/")[2])
        for name in names
    ]


def queued(fake_comfy, class_type: str) -> list[dict]:
    return [
        node
        for body in fake_comfy.prompts
        for node in body["prompt"].values()
        if node["class_type"] == class_type
    ]


def test_run_parts_draws_checks_and_frames_every_variation(fake_comfy, files):
    Engine(fake_comfy, {"this character wears": "hat, boots"})
    request = PartsRequest(("Hat",), 2, 5, "run/", ("Hat", "Boots"), WITCH)
    reports: list[tuple[float, str]] = []

    result = run(fake_comfy, request, files, reports)

    (images,) = result
    assert [path.parent for path in images] == [fake_comfy.output_root / "run"] * 2
    assert all(path.name.startswith("hat_") for path in images)
    (edit,) = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert "Erase the body and the boots." in edit["inputs"]["prompt"]
    drafts = [
        node["inputs"]["filename_prefix"]
        for node in queued(fake_comfy, "SaveImage")
        if DRAFT_FOLDER in node["inputs"]["filename_prefix"]
        and "find_" not in node["inputs"]["filename_prefix"]
    ]
    assert drafts == [f"run/{DRAFT_FOLDER}{name}" for name in ("source", "sharp", "edit_1")]
    assert fake_comfy.uploads[0]["filename"] == "witch.png"
    assert reports[0] == (0.0, "Reading the image")
    assert reports[-1] == (1.0, "Done")
    assert [f for f, _ in reports] == sorted(f for f, _ in reports)
    # The bar moves with each batch, not only when a part is done.
    assert any(0.2 < f < 0.95 and m.startswith("Drawing") for f, m in reports)


def test_run_parts_completes_a_part_sam_finds_from_its_locked_cut_out(fake_comfy, files):
    Engine(fake_comfy, {"worn on the body": "YES"}, found={"hat"})
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat", "Boots"), WITCH)
    reports: list[tuple[float, str]] = []

    run(fake_comfy, request, files, reports)

    edit, mended = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert edit["inputs"]["prompt"] == complete_prompt("Hat", worn=True)
    assert mended["inputs"]["prompt"] == mend_prompt("Hat")
    searched = [node["inputs"]["text"] for node in queued(fake_comfy, "CLIPTextEncode")]
    assert searched == ["hat", "hat:8", "boots", "boots:8", "hat", "skin"]
    drawing, finishing = (
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "KSampler" for node in body["prompt"].values())
    )
    assert loaded(drawing) == ["cut_1_sharp", "cut_1_sharp_lock"]
    # The drawing again, mended and without the lock, then the part's own pixels over it.
    assert loaded(finishing) == ["edit_1", "cut_1_sharp_own", "cut_1_sharp_kept"]
    (sampler,) = (node for node in finishing.values() if node["class_type"] == "KSampler")
    assert sampler["inputs"]["denoise"] == MEND_DENOISE
    lock = next(u for u in fake_comfy.uploads if u["filename"].endswith("_lock.png"))
    # Black over the cut-out's own pixels, white from its ragged edge outwards.
    redraw = read_mask(lock["data"])
    assert not redraw.rows[8] >> 8 & 1
    assert redraw.rows[4] >> 8 & 1
    assert "Finding the parts" in [message for _, message in reports]
    assert [f for f, _ in reports] == sorted(f for f, _ in reports)


def test_run_parts_tells_the_shape_of_a_part_that_is_mostly_hidden(fake_comfy, files):
    slivers = mask_bytes(16, 16, (1, 4, 15, 12), hole=(3, 4, 13, 12))
    Engine(fake_comfy, {"What shape": "round"}, found={"shield"}, cut=slivers)
    request = PartsRequest(("Shield",), 1, 5, "run/", ("Shield",), WITCH)

    run(fake_comfy, request, files)

    edit = queued(fake_comfy, "TextEncodeQwenImageEditPlus")[0]
    assert edit["inputs"]["prompt"] == complete_prompt("Shield", worn=False, shape="round")


def test_run_parts_lets_a_part_that_is_not_worn_take_its_whole_shape(fake_comfy, files):
    Engine(fake_comfy, found={"sword"})
    request = PartsRequest(("Sword",), 1, 5, "run/", ("Sword",), WITCH)

    run(fake_comfy, request, files)

    drawings = [
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "KSampler" for node in body["prompt"].values())
    ]
    assert [loaded(drawing) for drawing in drawings] == [
        ["cut_1_sharp", "cut_1_sharp_loose"],
        ["edit_1"],
    ]
    loose = read_mask(
        next(u for u in fake_comfy.uploads if u["filename"].endswith("_loose.png"))["data"]
    )
    # Black over the cut-out's own pixels, white everywhere else.
    assert not loose.rows[8] >> 8 & 1
    assert loose.rows[0] & 1
    last = queued(fake_comfy, "TextEncodeQwenImageEditPlus")[-1]
    assert last["inputs"]["prompt"] == product_prompt("Sword")


_TAIL = (2, 2, 10, 14)
_ROOT = (12, 2, 15, 14)


def _shades(*boxes: tuple[tuple[int, int, int, int], int]) -> bytes:
    # A gray cut-out on white with each box at its own brightness.
    rows = bytearray()
    for y in range(16):
        row = bytearray([255] * 16)
        for (left, top, right, bottom), value in boxes:
            if top <= y < bottom:
                row[left:right] = bytes([value] * (right - left))
        rows += b"\x00" + row
    return packed(16, 16, bytes(rows), color_type=0)


def test_run_parts_draws_a_piece_of_the_part_in_shadow_again(fake_comfy, files):
    # The root of a fox's tail shows between her legs, apart from the rest and far darker.
    tail = mask_bytes(16, 16, (2, 2, 15, 14), hole=(10, 0, 12, 16))
    Engine(fake_comfy, found={"tail"}, cut=tail, small=_shades((_TAIL, 200), (_ROOT, 40)))
    request = PartsRequest(("Tail",), 1, 5, "run/", ("Tail",), WITCH)

    run(fake_comfy, request, files)

    covering = next(
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "EmptyImage" for node in body["prompt"].values())
        and not any(node["class_type"] == "SAM3_Detect" for node in body["prompt"].values())
    )
    assert loaded(covering) == ["cut_1_sharp", "cut_1_sharp_cover"]
    cover = read_mask(
        next(u for u in fake_comfy.uploads if u["filename"].endswith("_cover.png"))["data"]
    )
    assert cover.rows[8] >> 13 & 1
    assert not cover.rows[8] >> 5 & 1
    drawing = next(
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "KSampler" for node in body["prompt"].values())
    )
    assert loaded(drawing) == ["cut_1_covered", "cut_1_sharp_loose"]
    lock = read_mask(
        next(u for u in fake_comfy.uploads if u["filename"].endswith("_loose.png"))["data"]
    )
    assert lock.rows[8] >> 13 & 1
    assert not lock.rows[8] >> 5 & 1


def test_engine_tools_measures_the_narrow_cuts_of_a_drawing_from_its_file(fake_comfy, files):
    tools = EngineTools(
        ComfyClient(fake_comfy.port), files, fake_comfy.output_root, "run/", lambda: False, {}
    )
    hat = files.with_name("hat.png")
    hat.write_bytes(png_bytes(192, 192, (20, 20, 120, 120), hole=(60, 20, 61, 120)))

    assert tools.slits(hat, None) == pytest.approx(100 / 9900)
    everything = Own(hat, hat, read_mask(mask_bytes(64, 64, (0, 0, 64, 64))))
    assert tools.slits(hat, everything) == 0


def test_engine_tools_names_a_drawing_it_cannot_read(fake_comfy, files):
    tools = EngineTools(
        ComfyClient(fake_comfy.port), files, fake_comfy.output_root, "run/", lambda: False, {}
    )
    files.write_bytes(b"not a picture")

    with pytest.raises(GenerationError, match=r"witch\.png"):
        tools.slits(files, None)


def test_run_parts_draws_the_edge_of_a_part_again_where_another_one_crossed_it(fake_comfy, files):
    # Hair falls over the right end of a hat: the cut leaves slits and stray hairs along it.
    hat, hair = (0, 0, 12, 16), (12, 0, 16, 16)
    Engine(
        fake_comfy,
        found={"hat"},
        cut=mask_bytes(16, 16, hat),
        small=_shades((hat, 40)),
        close_up=_shades((hat, 40), (hair, 200)),
    )
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    run(fake_comfy, request, files)

    lock = read_mask(
        next(u for u in fake_comfy.uploads if u["filename"].endswith("_loose.png"))["data"]
    )
    assert lock.rows[8] >> 9 & 1
    assert not lock.rows[8] >> 5 & 1
    # White over that edge would leave a white line where the editor's grid is coarser than it.
    assert not any(u["filename"].endswith("_cover.png") for u in fake_comfy.uploads)


def test_run_parts_keeps_the_own_pixels_of_a_worn_part_away_from_what_crossed_it(fake_comfy, files):
    hat, hair = (0, 0, 10, 16), (10, 0, 16, 16)
    Engine(
        fake_comfy,
        {"worn on the body": "YES"},
        found={"hat"},
        cut=mask_bytes(16, 16, hat),
        small=_shades((hat, 40)),
        close_up=_shades((hat, 40), (hair, 200)),
    )
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    run(fake_comfy, request, files)

    kept = read_mask(
        next(u for u in fake_comfy.uploads if u["filename"].endswith("_kept.png"))["data"]
    )
    assert kept.rows[8] >> 3 & 1
    assert not kept.rows[8] >> 13 & 1


def test_run_parts_leaves_a_mostly_hidden_worn_part_as_the_editor_drew_it(fake_comfy, files):
    # The editor draws it anywhere, so its own slivers may not meet the drawing.
    slivers = mask_bytes(16, 16, (1, 4, 15, 12), hole=(3, 4, 13, 12))
    Engine(fake_comfy, {"worn on the body": "YES"}, found={"hood"}, cut=slivers)
    request = PartsRequest(("Hood",), 1, 5, "run/", ("Hood",), WITCH)

    run(fake_comfy, request, files)

    assert not any(u["filename"].endswith("_kept.png") for u in fake_comfy.uploads)


def test_run_parts_keeps_every_piece_of_a_part_that_is_lit_alike(fake_comfy, files):
    tail = mask_bytes(16, 16, (2, 2, 15, 14), hole=(10, 0, 12, 16))
    Engine(fake_comfy, found={"tail"}, cut=tail, small=_shades((_TAIL, 200), (_ROOT, 160)))
    request = PartsRequest(("Tail",), 1, 5, "run/", ("Tail",), WITCH)

    run(fake_comfy, request, files)

    drawing = next(
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "KSampler" for node in body["prompt"].values())
    )
    assert loaded(drawing) == ["cut_1_sharp", "cut_1_sharp_loose"]
    assert not any(u["filename"].endswith("_cover.png") for u in fake_comfy.uploads)


def test_run_parts_cuts_from_the_sharp_frame_without_the_parts_in_front(fake_comfy, files):
    Engine(fake_comfy, found={"hat", "boots"})
    request = PartsRequest(("Hat", "Boots"), 1, 5, "run/", ("Hat", "Boots"), WITCH)

    run(fake_comfy, request, files)

    cutting = next(
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "ImageCompositeMasked" for node in body["prompt"].values())
    )
    # Both parts are the same size here, so neither is in front of the other.
    assert loaded(cutting) == ["sharp", "find_0_one", "find_1_one"]


def test_run_parts_draws_a_close_up_from_the_sharp_frame(fake_comfy, files):
    # The close-up of a part SAM misses is enlarged several times: cut from the frame the size of
    # the drawings, a small part reached the editor as a blur.
    Engine(fake_comfy, {"Locate the Hat": "[400, 400, 600, 600]"})
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    run(fake_comfy, request, files)

    drawing = next(
        body["prompt"]
        for body in fake_comfy.prompts
        if any(node["class_type"] == "KSampler" for node in body["prompt"].values())
    )
    assert loaded(drawing) == ["sharp"]
    (crop,) = [node for node in drawing.values() if node["class_type"] == "ImageCrop"]
    assert [crop["inputs"][key] for key in ("x", "y", "width", "height")] == [696, 696, 656, 656]


def test_run_parts_draws_all_parts_in_one_graph(fake_comfy, files):
    Engine(fake_comfy)
    request = PartsRequest(("Hat", "Dress", "Hat"), 2, 5, "run/", ("Hat", "Dress"), WITCH)

    hat, dress, other_hat = run(fake_comfy, request, files)

    assert [len(images) for images in (hat, dress, other_hat)] == [2, 2, 2]
    assert dress[0].name.startswith("dress_")
    assert len(set(hat + other_hat)) == 4
    drawing_graphs = [
        body
        for body in fake_comfy.prompts
        if any(n["class_type"] == "KSampler" for n in body["prompt"].values())
    ]
    assert len(drawing_graphs) == 1


def test_run_parts_asks_the_subject_when_the_card_has_none(fake_comfy, files):
    Engine(fake_comfy, {"main subject": "old lantern | OBJECT"})
    request = PartsRequest(("Handle",), 1, 5, "run/", ("Handle", "Glass"))

    run(fake_comfy, request, files)

    (edit,) = queued(fake_comfy, "TextEncodeQwenImageEditPlus")
    assert edit["inputs"]["prompt"].startswith("Image 1 shows an old lantern. Take it apart")


def test_run_parts_stops_when_cancelled(fake_comfy, files):
    Engine(fake_comfy)
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    with pytest.raises(GenerationCancelled):
        run(fake_comfy, request, files, cancelled=lambda: True)

    assert fake_comfy.prompts == []


def test_run_parts_fails_when_the_engine_saves_nothing(fake_comfy, files):
    Engine(fake_comfy)
    fake_comfy.respond = lambda nodes: {
        "outputs": {},
        "status": {"status_str": "success", "completed": True},
    }
    request = PartsRequest(("Hat",), 1, 5, "run/", ("Hat",), WITCH)

    with pytest.raises(GenerationError, match="framed subject"):
        run(fake_comfy, request, files)


def test_run_suggest_returns_the_parsed_suggestion(fake_comfy, files):
    graph = suggest_graph()
    fake_comfy.history_entry = {
        "outputs": {graph.text_node: {"text": ["witch | PERSON\nHat\n2. Cloak\nhat"]}},
        "status": {"status_str": "success", "completed": True},
    }
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    suggestion = run_suggest(
        ComfyClient(fake_comfy.port),
        graph,
        files,
        lambda fraction, message: None,
        lambda: False,
        poll_seconds=0.05,
    )

    assert suggestion.subject == WITCH
    assert suggestion.names == ("Body", "Head", "Hair", "Hat", "Cloak")
