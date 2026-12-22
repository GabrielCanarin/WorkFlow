from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from wf_create.core.cutout import Spot, find_spot
from wf_create.core.masks import Mask
from wf_create.core.part_prompts import (
    BALD_PROMPT,
    COLOR_PROBLEM,
    FINGERS_PROBLEM,
    GONE_PROBLEM,
    HAIR_PROMPT,
    ITEM_PROBLEM,
    MISSING_PROBLEM,
    SKIN_PROBLEM,
    WIG_PROMPT,
    Kind,
    Subject,
    clean_prompt,
    cleanup_prompt,
    complete_prompt,
    erase_prompt,
    figure_hair_prompt,
    mend_prompt,
    parse_items,
    product_prompt,
    shown_question,
    uncover_prompt,
)
from wf_create.core.parts_graph import ITEM_SIZE, PART_SIZE
from wf_create.runtime import part_agent
from wf_create.runtime.part_agent import (
    CLEAN_DENOISE,
    MEND_DENOISE,
    Ask,
    Attempt,
    Cut,
    Cutout,
    Drawer,
    Edit,
    Found,
    Judge,
    Own,
    best_of,
    part_key,
    plan_item,
    read_subject,
    run_tasks,
)

WITCH = Subject("witch", Kind.PERSON)
CAR = Subject("car", Kind.OBJECT)
AXE = Subject("axe", Kind.OBJECT)
REFERENCE = Path("source.png")
SHELL = Path("shell.png")
REGION = (100, 200, 300)


def own_of(name: str) -> Own:
    return Own(Path(f"{name}_own.png"), Path(f"{name}_kept.png"), Mask(8, 1, (0x0F,)))


class FakeTools:
    # Draws numbered files and answers each question with the first rule whose words it contains.
    def __init__(  # noqa: PLR0913 - what the fake engine answers, finds and cuts
        self,
        answers: Sequence[tuple[str, str]] = (),
        bad: set[str] = frozenset(),
        *,
        found: dict[str, int] | None = None,
        uncut: set[str] = frozenset(),
        copies: dict[str, tuple[str, ...]] | None = None,
        hidden: set[str] = frozenset(),
        wiped: set[str] = frozenset(),
        split: set[str] = frozenset(),
        slits: dict[str, float] | None = None,
        broken: set[str] = frozenset(),
    ):
        self.answers = list(answers)
        # Drawings on which the judge finds every problem it asks about, with the part still in
        # them, and drawings that came back with nothing in them.
        self.bad = set(bad)
        self.wiped = set(wiped)
        # The parts SAM marks in the picture, with the area of each, and the ones whose cut-out
        # comes back empty.
        self.found = found or {}
        self.uncut = set(uncut)
        # The other parts SAM counts among the copies of a part.
        self.copies = copies or {}
        # The parts that show little of the area they span, and the ones SAM finds as a big
        # piece and a smaller one beside it.
        self.hidden = set(hidden)
        self.split = set(split)
        # The drawings the judge finds broken, and how much of each its narrow cuts would fill.
        self.broken = set(broken)
        self.cut_shares = slits or {}
        self.edits: list[Edit] = []
        self.asks: list[Ask] = []
        self.located: list[list[str]] = []
        self.cuts: list[Cut] = []
        # The pixels each measured drawing keeps from the picture.
        self.measured: list[Own | None] = []
        # The kind of each batch, to count how often the engine would swap models.
        self.batches: list[str] = []

    def reference(self) -> Path:
        return REFERENCE

    def locate(self, names):
        self.located.append(list(names))
        return [self._mark(name) if name in self.found else None for name in names], SHELL

    def _mark(self, name: str) -> Found:
        # Each part on a line of its own in a small mask, so no two overlap unless copies says so.
        one = self._lines([name])
        pieces = [name] if name in self.split else []
        every = self._lines([name, *pieces, *self.copies.get(name, ())])
        spot = Spot(self.found[name], REGION)
        return Found(spot, Path(f"{name}_one.png"), Path(f"{name}_all.png"), one, every)

    def _lines(self, names: Sequence[str]) -> Mask:
        # The last line holds the smaller pieces of the split parts, beside their own line.
        lines = [0xFF * (name in names) for name in self.found]
        pieces = 0x0F * any(name in self.split for name in names[1:] or ())
        return Mask(8, len(self.found) + 1, (*lines, pieces))

    def cut(self, cuts):
        self.cuts += cuts
        return [
            None
            if cut.name in self.uncut
            else Cutout(
                Path(f"{cut.name}_cut.png"),
                Path(f"{cut.name}_lock.png"),
                Path(f"{cut.name}_loose.png"),
                cut.name in self.hidden,
                own_of(cut.name),
            )
            for cut in cuts
        ]

    def edit(self, edits):
        self.batches.append("edit")
        drawn = []
        for edit in edits:
            self.edits.append(edit)
            number = len(self.edits)
            drawn.append([Path(f"edit{number}_{n}.png") for n in range(edit.count)])
        return drawn

    def slits(self, image, own):
        self.measured.append(own)
        return self.cut_shares.get(image.name, 0.0)

    def ask(self, asks):
        self.batches.append("ask")
        self.asks += asks
        return [[self._answer(ask.image, q.text) for q in ask.questions] for ask in asks]

    def _answer(self, image: Path, text: str) -> str:
        if text.startswith("Does this picture show a"):
            return "NO" if image.name in self.wiped else "YES"
        for words, answer in self.answers:
            if words in text:
                return answer
        if image.name in self.broken and "broken" in text:
            return "YES"
        if image.name in self.bad:
            return "NO" if "same colors" in text else "YES"
        return "YES" if "same colors" in text else "NO"


def prompts(tools: FakeTools) -> list[str]:
    return [edit.prompt for edit in tools.edits]


def draw(tools: FakeTools, names: Sequence[str], count: int = 1, subject=WITCH, known=None):
    drawer = Drawer(tools, subject, known or names, 1)
    done = run_tasks(tools, drawer.tasks(names, count), lambda finished, message: None)
    return [done[part_key(name, index)] for index, name in enumerate(names)]


def run_one(tools: FakeTools, task):
    return run_tasks(tools, {"x#0": task}, lambda finished, message: None)["x#0"]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("A pointed hat, a dress, the boots, NONE", ["pointed hat", "dress", "boots"]),
        ("1. Hat\n- belt; hat\n", ["hat", "belt"]),
        ("3 buttons, - cape", ["3 buttons", "cape"]),
        ("NONE", []),
        ("No.", []),
        ("", []),
    ],
)
def test_items_reads_a_list_answer(text, found):
    assert parse_items(text) == found


def test_read_subject_keeps_the_card_subject_or_asks_with_the_worn_list():
    tools = FakeTools([("main subject", "red fox | CREATURE"), ("wears", "top, shorts")])

    assert read_subject(tools, WITCH) == (WITCH, ["top", "shorts"])
    assert read_subject(tools, None) == (Subject("fox", Kind.CREATURE), ["top", "shorts"])
    assert len(tools.asks[-1].questions) == 2
    assert read_subject(FakeTools([("main subject", "?")]), None)[0].kind is Kind.PERSON
    assert read_subject(FakeTools([("main subject", "car | OBJECT")]), None)[1] == []


def test_plan_item_erases_what_is_not_anatomy_or_a_piece_of_the_part():
    tools = FakeTools(
        [
            ("touch, cover or overlap", "belt, hands, sleeve, staff"),
            ("is the belt a piece", "YES"),
            ("worn on the body", "YES"),
        ]
    )

    plan = run_one(
        tools, plan_item(REFERENCE, WITCH, "dress", ["hat", "dress", "boots"], ["Hat", "Cape"])
    )

    assert plan.erase == ("hat", "boots", "sleeve", "staff", "cape")
    assert plan.worn


def test_plan_item_of_an_object_is_never_worn():
    tools = FakeTools([("worn on the body", "YES")])

    assert not run_one(tools, plan_item(REFERENCE, CAR, "wheel", [], [])).worn


def attempt(tools: FakeTools, repairs=None) -> Attempt:
    def drawing(count: int, round_: int, fixes: str) -> Edit:
        return Edit(REFERENCE, "Keep the hat." + fixes, count, round_, "Drawing the hat")

    judge = Judge(
        (part_agent.Question("same colors?"),), (COLOR_PROBLEM,), frozenset({COLOR_PROBLEM})
    )
    return Attempt(drawing, judge, "hat", repairs or {})


def test_best_of_redraws_only_the_failed_slot_with_its_fix():
    tools = FakeTools(bad={"edit1_1.png"})

    result = run_one(tools, best_of(attempt(tools), 2))

    assert result == [Path("edit1_0.png"), Path("edit2_0.png")]
    again = tools.edits[1]
    assert again.prompt == "Keep the hat. The hat keeps exactly the same colors as in image 1."
    assert (again.count, again.seed) == (1, 1)


def test_best_of_keeps_the_first_drawing_when_every_round_fails():
    tools = FakeTools(bad={"edit1_0.png", "edit2_0.png", "edit3_0.png"})

    assert run_one(tools, best_of(attempt(tools), 1)) == [Path("edit1_0.png")]
    assert len(tools.edits) == part_agent.ROUNDS


def test_best_of_repairs_the_drawing_instead_of_redrawing():
    tools = FakeTools(bad={"edit1_0.png"})

    def repair(image: Path, number: int) -> Edit:
        return Edit(image, "Clean it.", 1, number, "Cleaning the hat")

    result = run_one(tools, best_of(attempt(tools, {COLOR_PROBLEM: repair}), 1))

    assert result == [Path("edit2_0.png")]
    assert (tools.edits[1].image, tools.edits[1].prompt) == (Path("edit1_0.png"), "Clean it.")


def two_repairs() -> dict[str, part_agent.Repair]:
    def repair(prompt: str) -> part_agent.Repair:
        return lambda image, number: Edit(image, prompt, 1, number, "Cleaning the hat")

    return {ITEM_PROBLEM + "belt": repair("No belt."), ITEM_PROBLEM + "bag": repair("No bag.")}


def two_checks() -> Judge:
    questions = tuple(part_agent.Question(f"Is there a {name}?") for name in ("belt", "bag"))
    return Judge(questions, (ITEM_PROBLEM + "belt", ITEM_PROBLEM + "bag"))


def test_best_of_makes_every_repair_of_a_drawing_before_checking_it_again():
    # A check in between takes as long as the repair itself (real PC test).
    tools = FakeTools(bad={"edit1_0.png"})
    drawing = replace(attempt(tools, two_repairs()), judge=two_checks())

    result = run_one(tools, best_of(drawing, 1))

    assert result == [Path("edit3_0.png")]
    assert [(edit.image, edit.prompt) for edit in tools.edits[1:]] == [
        (Path("edit1_0.png"), "No belt."),
        (Path("edit2_0.png"), "No bag."),
    ]
    assert tools.batches == ["edit", "ask", "edit", "edit", "ask"]


def test_best_of_keeps_the_earlier_repair_when_the_last_one_did_harm():
    tools = FakeTools(bad={"edit1_0.png", "edit3_0.png"})
    drawing = replace(attempt(tools, two_repairs()), judge=two_checks())

    result = run_one(tools, best_of(drawing, 1))

    assert result == [Path("edit2_0.png")]
    assert len(tools.edits) == 3


def test_a_thing_whose_eraser_wipes_the_item_is_the_item_itself():
    # A bracelet is a gold ring: it was drawn and erased three times over (real PC test).
    tools = FakeTools([("Is there a ring", "YES")], wiped={"edit2_0.png"})

    drawn = draw(tools, ["Bracelet"], known=["Bracelet", "Ring"])

    assert drawn == [[Path("edit1_0.png")]]
    assert len(tools.edits) == 2


def test_a_thing_that_outlives_its_eraser_and_shows_in_two_drawings_is_the_item_itself():
    tools = FakeTools([("Is there a ring", "YES")])

    drawn = draw(tools, ["Bracelet"], known=["Bracelet", "Ring"])

    assert drawn == [[Path("edit1_0.png")]]
    assert [prompt == erase_prompt("ring") for prompt in prompts(tools)] == [False, True, False]


def test_two_drawings_of_one_item_that_look_like_another_row_are_not_drawn_again():
    tools = FakeTools([("Is there a ring", "YES")])

    draw(tools, ["Bracelet"], count=2, known=["Bracelet", "Ring"])

    assert prompts(tools)[1:] == [erase_prompt("ring")] * 2


def test_a_body_that_keeps_an_item_is_drawn_again_every_round():
    # A body is never what it still wears, however often its eraser fails.
    tools = FakeTools([("Is there a dress", "YES")])

    draw(tools, ["Body"], known=["Body", "Dress"])

    assert prompts(tools).count(erase_prompt("dress")) == part_agent.ROUNDS
    assert len(tools.edits) == 2 * part_agent.ROUNDS


def test_a_worn_item_is_checked_for_skin_close_up_and_cleaned():
    tools = FakeTools([("worn on the body", "YES"), ("wears", "hat")], bad={"edit1_0.png"})

    assert draw(tools, ["Dress"], known=["Dress", "Hat"]) == [[Path("edit3_0.png")]]
    assert prompts(tools)[0].startswith("Erase the witch from image 1 and keep ONLY the Dress")
    assert prompts(tools)[1].startswith("Image 1 shows a Dress on an invisible witch")
    assert prompts(tools)[2] == erase_prompt("hat")
    judged = [ask for ask in tools.asks if ask.framed][-1]
    assert sum(q.region is not None for q in judged.questions) == len(part_agent.TILES)
    assert any("Is there a hat" in q.text for q in judged.questions)


def test_something_left_in_a_drawing_is_erased_alone_from_it():
    tools = FakeTools([("wears", "belt"), ("worn on the body", "NO"), ("Is there a belt", "YES")])

    draw(tools, ["Staff"])

    assert prompts(tools)[1] == erase_prompt("belt")
    assert tools.edits[1].image == Path("edit1_0.png")


def test_fingers_left_in_a_worn_item_are_erased_alone():
    tools = FakeTools([("worn on the body", "YES"), ("fingers stick out", "YES")])

    draw(tools, ["Gloves"])

    assert prompts(tools)[1] == erase_prompt("fingers")
    assert tools.edits[1].image == Path("edit1_0.png")


def test_a_person_body_keeps_its_own_look_and_is_made_bald():
    tools = FakeTools([("any hair on this head", "YES")])

    draw(tools, ["Body"])

    assert tools.edits[0].second is None
    assert prompts(tools)[1] == BALD_PROMPT


def test_head_and_hair_come_from_one_head_with_its_hair():
    tools = FakeTools()

    draw(tools, ["Head", "Hair"])

    assert prompts(tools)[0].startswith("Show only the head of the witch")
    assert tools.edits[0].image == REFERENCE
    assert prompts(tools)[1:] == [BALD_PROMPT, HAIR_PROMPT]
    assert tools.edits[1].image == tools.edits[2].image == Path("edit1_0.png")


def test_a_masked_head_is_uncovered_by_editing_the_drawn_head():
    tools = FakeTools([("Is there a mask", "YES")])

    draw(tools, ["Head"])

    assert prompts(tools)[1] == uncover_prompt(WITCH)
    assert tools.edits[1].image == Path("edit1_0.png")
    # The whole figure shows the editor the face's art style.
    assert tools.edits[1].second == REFERENCE


def test_an_object_main_body_takes_off_the_other_rows():
    tools = FakeTools()

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    assert "remove its wheels, glass completely" in prompts(tools)[0]


def test_every_part_is_drawn_in_one_batch_and_checked_in_one_batch():
    tools = FakeTools([("wears", "hat, boots")])

    result = draw(tools, ["Body", "Head", "Hair", "Hat", "Boots"], count=2)

    assert [len(images) for images in result] == [2, 2, 2, 2, 2]
    # Read the image, plan the items, draw the body, items and head, check them, ask whether each
    # item came as a pair, then draw the bald head and the hair from the head and check those.
    assert tools.batches == ["ask", "ask", "ask", "edit", "ask", "ask", "edit", "ask"]


def test_an_item_drawn_as_a_pair_keeps_only_the_better_one():
    tools = FakeTools([("two or more copies of the same Boot", "YES"), ("LEFT one or", "RIGHT")])

    assert draw(tools, ["Boots"]) == [[Path("edit2_0.png")]]
    assert prompts(tools)[-1].startswith("Erase the left Boot completely")
    assert "Keep only the right Boot" in prompts(tools)[-1]


def test_an_item_and_the_head_are_drawn_from_close_ups_of_where_they_are():
    tools = FakeTools(
        [("Locate the head", "[465, 380, 532, 460]"), ("Locate the", "[480, 456, 507, 472]")]
    )

    draw(tools, ["Head", "Necklace"])

    regions = {edit.prompt.split()[0]: edit.region for edit in tools.edits}
    assert regions["Show"] == (408, 328, 205)
    assert regions["Erase"] == (403, 373, 205)
    # The bald head is drawn from the drawn head, not from the subject.
    assert regions["Make"] is None


def test_a_person_body_is_drawn_in_the_skin_color_the_picture_shows():
    tools = FakeTools([("color is this character's skin", "Green.")])

    draw(tools, ["Body"])

    assert "smooth simple green skin" in prompts(tools)[0]


def test_a_creature_body_is_not_asked_for_a_skin_color():
    tools = FakeTools()

    draw(tools, ["Body"], subject=Subject("wolf", Kind.CREATURE))

    planned = [
        question.text for ask in tools.asks[1:] if not ask.framed for question in ask.questions
    ]
    assert not any("skin" in text for text in planned)


def test_the_body_takes_off_every_listed_item_even_wings_that_count_as_anatomy():
    tools = FakeTools()

    draw(tools, ["Body"], known=["Body", "Wings", "Mask", "Hair"])

    assert "carries or holds (wings, mask, all of its hair)" in prompts(tools)[0]
    assert any(
        "Is there a wings" in q.text or "Is there wings" in q.text
        for a in tools.asks
        for q in a.questions
    )


def test_wings_are_never_drawn_as_worn_even_when_the_model_says_so():
    tools = FakeTools([("worn on the body", "YES")])

    draw(tools, ["Wings"])

    assert "dark inside lining" not in prompts(tools)[0]


def test_an_item_drawn_alone_is_kept_as_drawn():
    tools = FakeTools()

    assert draw(tools, ["Sword"]) == [[Path("edit1_0.png")]]
    assert len(tools.edits) == 1


def test_two_rows_with_one_name_get_their_own_drawings():
    tools = FakeTools()

    first, second = draw(tools, ["Hat", "Hat"])

    assert first != second


def test_skin_and_items_weigh_more_than_colour():
    assert part_agent.score((SKIN_PROBLEM,)) > part_agent.score((ITEM_PROBLEM + "x",))
    assert part_agent.score((ITEM_PROBLEM + "x",)) > part_agent.score((COLOR_PROBLEM,))
    assert part_agent.score(()) == 0


def test_a_drawing_without_the_part_is_worse_than_every_other_problem_together():
    left_over = tuple(ITEM_PROBLEM + str(number) for number in range(part_agent.MAX_ERASED))
    others = (SKIN_PROBLEM, FINGERS_PROBLEM, COLOR_PROBLEM, MISSING_PROBLEM, *left_over)

    assert part_agent.score((GONE_PROBLEM,)) > part_agent.score(others)


def test_an_item_drawn_from_the_picture_is_asked_if_it_is_there():
    tools = FakeTools()

    draw(tools, ["Ring"])

    asked = [question.text for ask in tools.asks if ask.framed for question in ask.questions]
    assert shown_question("Ring") in asked


@pytest.mark.parametrize(
    ("box", "compared"), [("[508, 783, 525, 792]", False), ("[400, 400, 500, 480]", True)]
)
def test_an_item_a_few_pixels_wide_is_not_compared_with_the_picture(box, compared):
    tools = FakeTools([("Locate the", box)])

    draw(tools, ["Bracelet"])

    asked = [question for ask in tools.asks if ask.framed for question in ask.questions]
    assert any(question.paired for question in asked) == compared


def test_a_cleanup_that_wipes_the_drawing_is_thrown_away():
    later = {f"edit{number}_0.png" for number in range(2, 20)}
    answers = [("worn on the body", "YES"), ("two or more copies", "NO")]
    tools = FakeTools(answers, bad={"edit1_0.png"}, wiped=later)

    drawn = draw(tools, ["Bracelet"])

    assert drawn == [[Path("edit1_0.png")]]


def test_items_draw_smaller_than_the_body_head_and_hair():
    tools = FakeTools()

    draw(tools, ["Body", "Head", "Hat"])

    sizes = {edit.prompt.split()[0]: edit.size for edit in tools.edits}
    assert sizes["Remove"] == sizes["Show"] == PART_SIZE
    assert sizes["Erase"] == ITEM_SIZE < PART_SIZE


def test_a_creature_with_a_hair_row_has_its_hair_taken_off_the_body():
    tools = FakeTools([("any hair on this head", "YES")])

    draw(tools, ["Body"], subject=Subject("demon", Kind.CREATURE), known=["Body", "Hair"])

    assert "all of its hair" in prompts(tools)[0]
    assert prompts(tools)[1] == BALD_PROMPT


def test_long_hair_is_drawn_from_a_close_up_of_all_of_it():
    tools = FakeTools(
        [("Locate the hair", "[300, 100, 700, 900]"), ("Locate the head", "[420, 100, 580, 250]")]
    )

    draw(tools, ["Hair"])

    hair = next(edit for edit in tools.edits if "empty wig" in edit.prompt)
    assert hair.image == REFERENCE
    assert hair.prompt == figure_hair_prompt(WITCH)


def test_short_hair_is_drawn_from_the_head():
    tools = FakeTools(
        [("Locate the hair", "[400, 90, 600, 300]"), ("Locate the head", "[420, 100, 580, 250]")]
    )

    draw(tools, ["Hair"])

    assert prompts(tools)[-1] == HAIR_PROMPT
    assert tools.edits[-1].image == Path("edit1_0.png")


def test_an_item_sam_finds_is_completed_from_its_locked_cut_out():
    tools = FakeTools(found={"Hat": 5000})

    draw(tools, ["Hat"])

    edit = tools.edits[0]
    assert (edit.image, edit.lock) == (Path("Hat_cut.png"), Path("Hat_loose.png"))
    assert edit.prompt == complete_prompt("Hat", worn=False)
    assert (edit.size, edit.region) == (ITEM_SIZE, None)
    assert tools.cuts == [Cut("Hat", REGION, Path("Hat_one.png"), ())]


def test_a_cut_out_loses_the_smaller_parts_in_front_of_it():
    tools = FakeTools(found={"Dress": 9000, "Belt": 500, "Cape": 20000})

    draw(tools, ["Dress"], known=["Dress", "Belt", "Cape", "Ring"])

    assert tools.located == [["Dress", "Belt", "Cape", "Ring"]]
    assert tools.cuts[0].others == (Path("Belt_all.png"),)


@pytest.mark.parametrize("tools", [FakeTools(), FakeTools(found={"Hat": 5000}, uncut={"Hat"})])
def test_an_item_sam_misses_or_cannot_cut_is_drawn_from_the_picture(tools):
    draw(tools, ["Hat"])

    assert prompts(tools)[0].startswith("Erase the witch from image 1 and keep ONLY the Hat")
    assert (tools.edits[0].image, tools.edits[0].lock) == (REFERENCE, None)


def test_a_cut_item_is_judged_only_on_what_the_editor_added():
    tools = FakeTools([("worn on the body", "YES")], found={"Dress": 9000})

    draw(tools, ["Dress"], known=["Dress", "Hat"])

    asked = [question.text for ask in tools.asks if ask.framed for question in ask.questions]
    assert any("Is there a hat" in text for text in asked)
    assert not any("same colors" in text or "two or more copies" in text for text in asked)
    assert shown_question("Dress") not in asked
    assert prompts(tools) == [complete_prompt("Dress", worn=True), mend_prompt("Dress")]


def test_a_cut_item_is_not_asked_about_a_part_that_does_not_touch_it():
    # The editor sees only the cut-out, so it cannot draw a part from somewhere else.
    rows = {"Hat": 900, "Mask": 300, "Belt": 300, "Socks": 200, "Boots": 500}
    tools = FakeTools(found=rows)

    draw(tools, ["Hat"], known=[*rows, "Ring"])

    asked = [question.text for ask in tools.asks if ask.framed for question in ask.questions]
    assert [text for text in asked if "boots" in text] == []
    assert [text for text in asked if "Is there a mask" in text or "Is there a ring" in text]


def test_a_part_torn_in_the_picture_is_not_asked_if_it_is_broken():
    # Ripped jeans were called broken in every drawing and drawn again for nothing (real PC test).
    tools = FakeTools(
        [("worn on the body", "YES"), ("broken, with a hole, a gap", "YES")], found={"Shorts": 900}
    )

    draw(tools, ["Shorts"])

    planned = [q for ask in tools.asks if not ask.framed for q in ask.questions]
    assert [q.region for q in planned if "broken" in q.text] == [(*REGION, REGION[-1])]
    assert not any("broken" in q.text for ask in tools.asks if ask.framed for q in ask.questions)
    assert prompts(tools) == [complete_prompt("Shorts", worn=True), mend_prompt("Shorts")]


def test_a_cut_item_with_nothing_to_ask_about_is_not_judged():
    tools = FakeTools(found={"Sword": 700})

    draw(tools, ["Sword"])

    assert not any(ask.framed for ask in tools.asks)
    assert len(tools.edits) == 2


def test_a_cut_item_that_is_not_worn_may_take_its_whole_shape():
    # Drawn only close to its own pixels, a fox's tail ended in the straight edges of the room it
    # was given, and a wheel kept the flat side the car's body cut into it (real PC tests).
    tools = FakeTools(found={"Tail": 5000})

    draw(tools, ["Tail"])

    assert tools.edits[0].lock == Path("Tail_loose.png")


def test_a_worn_cut_item_is_drawn_only_close_to_its_own_pixels():
    # Free to draw anywhere, the editor gave a fingerless glove fingers and a boot its pair (real
    # PC tests).
    tools = FakeTools([("worn on the body", "YES")], found={"Gloves": 900})

    draw(tools, ["Gloves"])

    assert tools.edits[0].lock == Path("Gloves_lock.png")


def test_a_cut_item_that_is_not_worn_ends_as_a_product_photo():
    tools = FakeTools(found={"Sword": 700})

    assert draw(tools, ["Sword"]) == [[Path("edit2_0.png")]]

    last = tools.edits[-1]
    assert (last.image, last.prompt) == (Path("edit1_0.png"), product_prompt("Sword"))
    assert (last.lock, last.size, last.count) == (None, ITEM_SIZE, 1)


def test_a_repair_of_a_cut_item_keeps_its_own_pixels_locked():
    tools = FakeTools(
        [("worn on the body", "YES"), ("fingers stick out", "YES")], found={"Gloves": 900}
    )

    draw(tools, ["Gloves"])

    repair = tools.edits[1]
    assert repair.prompt == erase_prompt("fingers")
    assert (repair.image, repair.lock) == (Path("edit1_0.png"), Path("Gloves_lock.png"))


def test_hair_sam_finds_is_completed_as_a_wig_without_drawing_the_head():
    tools = FakeTools(found={"Hair": 8000})

    draw(tools, ["Hair"])

    assert prompts(tools)[0] == WIG_PROMPT
    assert (tools.edits[0].image, tools.edits[0].lock) == (
        Path("Hair_cut.png"),
        Path("Hair_lock.png"),
    )
    # Hair is mostly hidden by the head, so the editor may draw anywhere around it.
    assert tools.cuts[0].free


def test_hair_sam_finds_is_not_redrawn_as_a_product_photo():
    # Shown on its own as a product photo, a boy's long hair came back seen from behind.
    tools = FakeTools(found={"Hair": 8000})

    draw(tools, ["Hair"])

    assert prompts(tools) == [WIG_PROMPT, clean_prompt("Hair")]


def test_the_head_is_still_drawn_for_a_head_row_beside_cut_hair():
    tools = FakeTools(found={"Hair": 8000})

    draw(tools, ["Head", "Hair"])

    assert prompts(tools)[0].startswith("Show only the head of the witch")
    assert BALD_PROMPT in prompts(tools)
    assert HAIR_PROMPT not in prompts(tools)


def test_an_object_body_keeps_its_own_pixels_when_sam_finds_every_piece():
    tools = FakeTools(found={"Wheels": 4000, "Glass": 2000})

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    assert (tools.edits[0].image, tools.edits[0].lock) == (REFERENCE, SHELL)
    assert tools.cuts == []


def test_an_object_body_with_every_piece_marked_is_drawn_once_and_not_asked_about():
    # Its pieces are white under the lock already; asked anyway, the judge saw wheels in the
    # empty wheel wells and the body was drawn twelve times (real PC test).
    tools = FakeTools(found={"Wheels": 4000, "Glass": 2000}, bad={"edit1_0.png"})

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    assert prompts(tools).count(prompts(tools)[0]) == 1
    assert not any(ask.framed for ask in tools.asks)


def test_an_object_body_is_asked_only_about_the_piece_sam_missed():
    tools = FakeTools(found={"Wheels": 4000}, bad={"edit1_0.png"})

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    asked = [question.text for ask in tools.asks if ask.framed for question in ask.questions]
    assert all("glass" in text for text in asked)
    assert tools.edits[0].lock == SHELL
    # The missed piece is still in the locked pixels, so its eraser works without the lock.
    assert [(edit.prompt, edit.lock) for edit in tools.edits[1:]] == [
        (erase_prompt("glass"), None),
        (clean_prompt("Main body"), None),
    ]


def test_an_object_body_is_drawn_whole_when_sam_finds_no_piece():
    tools = FakeTools()

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    assert tools.edits[0].lock is None
    assert len(tools.edits) == 1


def test_a_person_body_always_loses_its_hair():
    tools = FakeTools()

    draw(tools, ["Body"])

    assert "all of its hair" in prompts(tools)[0]


def test_nothing_is_located_when_no_asked_row_is_cut_from_the_picture():
    tools = FakeTools(found={"Hat": 5000})

    draw(tools, ["Body", "Head"], known=["Body", "Head", "Hat"])

    assert tools.located == []


def test_a_cut_item_is_completed_once_and_only_repaired_after_that():
    # Its own pixels are locked, so a second drawing could not change what the judge saw in them.
    tools = FakeTools(
        [("worn on the body", "YES"), ("broken", "NO")],
        bad={"edit1_0.png", "edit2_0.png", "edit3_0.png"},
        found={"Mask": 900},
    )

    draw(tools, ["Mask"])

    assert prompts(tools).count(complete_prompt("Mask", worn=True)) == 1
    assert prompts(tools)[1:] == [
        cleanup_prompt(WITCH, "Mask"),
        erase_prompt("fingers"),
        mend_prompt("Mask"),
    ]


def test_an_object_part_sam_finds_in_pieces_is_cut_whole():
    # The handle across an axe's head split it into two blades.
    tools = FakeTools(found={"Handle": 4000, "Blade": 9000}, split={"Blade"})

    draw(tools, ["Blade"], subject=AXE, known=["Handle", "Blade"])

    (cut,) = tools.cuts
    assert (cut.own, cut.every) == (Path("Blade_all.png"), True)
    whole = tools.locate(["Blade"])[0][0].small_every
    assert cut.region == find_spot(whole, PART_SIZE).region


@pytest.mark.parametrize(("name", "subject"), [("Staff", WITCH), ("Wheels", CAR)])
def test_a_character_part_or_a_set_in_pieces_keeps_its_best_copy(name, subject):
    tools = FakeTools(found={name: 9000}, split={name})

    draw(tools, [name], subject=subject)

    assert (tools.cuts[0].own, tools.cuts[0].every) == (Path(f"{name}_one.png"), False)


def test_a_worn_cut_item_the_judge_finds_broken_is_drawn_again_from_its_cut_out():
    # Where a belt crossed a knight's armor, one drawing closed the armor over it and the next
    # left it open with a dark band (real PC tests).
    tools = FakeTools(
        [("worn on the body", "YES")], found={"Torso armor": 900}, broken={"edit1_0.png"}
    )

    draw(tools, ["Torso armor"])

    first, again = tools.edits[:2]
    assert again.prompt == complete_prompt("Torso armor", worn=True)
    assert (again.image, again.lock) == (first.image, first.lock)
    assert again.seed != first.seed
    assert prompts(tools)[2:] == [mend_prompt("Torso armor")]


def test_fingers_are_erased_only_when_the_skin_cleanup_left_them():
    # Erased from a glove that has none left, the fingers could be the glove's own.
    tools = FakeTools([("worn on the body", "YES")], bad={"edit1_0.png"}, found={"Gloves": 900})

    draw(tools, ["Gloves"])

    assert erase_prompt("fingers") not in prompts(tools)


def test_a_cut_item_that_is_not_worn_is_not_asked_if_it_is_broken():
    # It ends as a product photo, which draws it whole anyway.
    tools = FakeTools(found={"Sword": 700})

    draw(tools, ["Sword"])

    assert not any("broken" in q.text for ask in tools.asks if ask.framed for q in ask.questions)


def test_a_cut_part_named_as_a_pair_keeps_only_the_better_one():
    # SAM marked both of a fox girl's ears as its best copy of "ears".
    answers = [("two or more copies of the same Ear", "YES"), ("LEFT one or", "LEFT")]
    tools = FakeTools(answers, found={"Ears": 900})

    draw(tools, ["Ears"])

    assert "Keep only the left Ear" in prompts(tools)[-1]


def test_a_cut_part_named_as_a_pair_keeps_one_after_its_product_photo():
    # As a product photo, the one ear kept of a fox girl's pair came back as a pair again.
    answers = [("two or more copies of the same Ear", "YES"), ("LEFT one or", "LEFT")]
    tools = FakeTools(answers, found={"Ears": 900})

    draw(tools, ["Ears"])

    assert prompts(tools)[-2:-1] == [product_prompt("Ears")]
    assert tools.edits[-1].image == Path(f"edit{len(tools.edits) - 1}_0.png")


@pytest.mark.parametrize(
    ("tools", "name", "subject", "known"),
    [
        (FakeTools(found={"Hair": 8000}), "Hair", WITCH, []),
        (FakeTools(found={"Wheels": 4000}), "Main body", CAR, ["Wheels"]),
    ],
)
def test_a_part_drawn_around_its_locked_pixels_ends_drawn_again_lightly_and_unlocked(
    tools, name, subject, known
):
    # Where its own pixels met the drawn ones, a witch's hair kept stair-step edges, seams and
    # specks; drawn again lightly without the lock, they went away and every shape stayed (real
    # PC tests).
    (images,) = draw(tools, [name], subject=subject, known=[name, *known])

    last = tools.edits[-1]
    assert images == [Path(f"edit{len(tools.edits)}_0.png")]
    assert (last.image, last.prompt) == (
        Path(f"edit{len(tools.edits) - 1}_0.png"),
        clean_prompt(name),
    )
    assert (last.lock, last.count, last.denoise) == (None, 1, CLEAN_DENOISE)
    assert 0 < CLEAN_DENOISE < 1


def test_a_worn_part_ends_mended():
    # The tears and threads of a witch's hat and dress became holes and loose bits in 3D. The
    # light redraw kept them, and drawn from nothing the dress lost its slit (real PC tests).
    tools = FakeTools([("worn on the body", "YES")], found={"Dress": 9000})

    (images,) = draw(tools, ["Dress"])

    last = tools.edits[-1]
    assert images == [Path(f"edit{len(tools.edits)}_0.png")]
    assert last.image == Path(f"edit{len(tools.edits) - 1}_0.png")
    assert last.prompt == mend_prompt("Dress")
    assert (last.lock, last.count, last.denoise) == (None, 1, MEND_DENOISE)
    assert CLEAN_DENOISE < MEND_DENOISE < 1


def test_a_worn_part_gets_its_own_pixels_back_after_the_mend():
    # The mend took the vines off a hat and the scratches off a helmet (real PC test).
    tools = FakeTools([("worn on the body", "YES")], found={"Hat": 9000})

    draw(tools, ["Hat"], count=2)

    draft, *mends = tools.edits
    assert draft.own is None
    assert [mend.own for mend in mends] == [own_of("Hat")] * 2
    assert tools.measured == [own_of("Hat")] * 2


def test_a_mended_part_that_kept_its_cuts_is_mended_again_and_the_most_whole_one_stays():
    # One seed closed the notches in a hat's brim and the next cut them clean through (real PC
    # tests).
    shares = {"edit2_0.png": 0.01, "edit3_0.png": 0.004, "edit3_1.png": 0.0002}
    tools = FakeTools([("worn on the body", "YES")], found={"Hat": 9000}, slits=shares)

    (images,) = draw(tools, ["Hat"])

    first, again = tools.edits[-2:]
    assert images == [Path("edit3_1.png")]
    assert again == replace(first, count=again.count, seed=again.seed)
    assert again.seed != first.seed


def test_a_part_whose_cuts_are_its_own_keeps_its_first_mend_when_no_other_is_more_whole():
    # The links of a chain leave narrow gaps in every drawing of it.
    shares = {"edit2_0.png": 0.1, "edit3_0.png": 0.1, "edit3_1.png": 0.12}
    tools = FakeTools([("worn on the body", "YES")], found={"Necklace": 900}, slits=shares)

    assert draw(tools, ["Necklace"]) == [[Path("edit2_0.png")]]


def test_a_worn_cut_pair_keeps_one_before_it_is_mended():
    answers = [
        ("worn on the body", "YES"),
        ("two or more copies of the same Glove", "YES"),
        ("LEFT one or", "LEFT"),
    ]
    tools = FakeTools(answers, found={"Gloves": 900})

    draw(tools, ["Gloves"])

    assert "Keep only the left Glove" in prompts(tools)[-2]
    assert prompts(tools)[-1] == mend_prompt("Gloves")
    assert tools.edits[-1].image == Path(f"edit{len(tools.edits) - 1}_0.png")
    # The other glove is still among the pair's own pixels, so they are not put back.
    assert tools.edits[-1].own is None


def test_a_worn_cut_pair_drawn_as_one_gets_its_own_pixels_back():
    tools = FakeTools([("worn on the body", "YES")], found={"Gloves": 900})

    draw(tools, ["Gloves"])

    assert tools.edits[-1].own == own_of("Gloves")


def test_a_part_drawn_unlocked_is_not_drawn_again_lightly():
    tools = FakeTools(found={"Sword": 700})

    draw(tools, ["Sword", "Body"])

    assert all(edit.denoise == 1 for edit in tools.edits)


def test_a_body_asks_about_extra_anatomy_but_not_the_kind_every_body_has():
    # Erasing a fox girl's "ears" from her body took the head with them.
    answers = [("Is there an ears", "YES"), ("Is there a tail", "YES")]
    tools = FakeTools(answers)

    draw(tools, ["Body"], known=["Body", "Ears", "Tail"])

    assert "ears" in prompts(tools)[0]
    assert erase_prompt("tail") in prompts(tools)
    assert erase_prompt("ears") not in prompts(tools)


def test_a_part_sam_counts_among_another_parts_copies_loses_only_its_best_copy():
    # A face mask counted as a second bandana: taking every bandana off it left no mask.
    tools = FakeTools(found={"Mask": 900, "Bandana": 500}, copies={"Bandana": ("Mask",)})

    draw(tools, ["Mask"], known=["Mask", "Bandana"])

    assert tools.cuts[0].others == (Path("Bandana_one.png"),)


def test_a_cut_item_is_planned_with_two_questions():
    # Nothing around a cut-out is erased by name, so only its lining and its tears are asked about.
    tools = FakeTools([("wears", "cape, boots")], found={"Hat": 5000})

    draw(tools, ["Hat"], known=["Hat", "Boots"])

    planned = [ask for ask in tools.asks[1:] if not ask.framed]
    assert ["worn on the body" in q.text for ask in planned for q in ask.questions] == [True, False]
    assert "broken" in planned[0].questions[1].text


def test_a_cut_part_of_an_object_needs_no_plan():
    tools = FakeTools(found={"Wheels": 4000})

    draw(tools, ["Wheels"], subject=CAR)

    assert not any("worn on the body" in q.text for ask in tools.asks for q in ask.questions)


def test_a_mostly_hidden_cut_item_is_drawn_in_the_shape_the_vision_model_names():
    tools = FakeTools([("What shape", "Round.")], found={"Shield": 700}, hidden={"Shield"})

    draw(tools, ["Shield"])

    assert prompts(tools) == [
        complete_prompt("Shield", worn=False, shape="round"),
        product_prompt("Shield"),
    ]


def test_a_cut_item_that_shows_is_not_asked_for_its_shape():
    tools = FakeTools([("What shape", "Round.")], found={"Shield": 700})

    draw(tools, ["Shield"])

    assert not any("What shape" in q.text for ask in tools.asks for q in ask.questions)
    assert prompts(tools)[0] == complete_prompt("Shield", worn=False)
