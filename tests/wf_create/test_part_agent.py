from collections.abc import Sequence
from pathlib import Path

import pytest

from wf_create.core.part_prompts import (
    BALD_PROMPT,
    COLOR_PROBLEM,
    HAIR_PROMPT,
    ITEM_PROBLEM,
    SKIN_PROBLEM,
    Kind,
    Subject,
)
from wf_create.core.parts_graph import Question
from wf_create.runtime import part_agent
from wf_create.runtime.part_agent import Attempt, Drawer, best_of, items, plan_item, subject_of

WITCH = Subject("witch", Kind.PERSON)
CAR = Subject("car", Kind.OBJECT)
REFERENCE = Path("source.png")
MANNEQUIN = Path("mannequin.png")


class FakeTools:
    # Draws numbered files and answers each question with the first rule whose words it contains.
    def __init__(self, answers: Sequence[tuple[str, str]] = (), bad: set[str] = frozenset()):
        self.answers = list(answers)
        # Drawings for which every yes-or-no problem question answers YES.
        self.bad = set(bad)
        self.edits: list[tuple[Path, str, int, int, Path | None]] = []
        self.asked: list[tuple[Path, tuple[Question, ...], bool]] = []

    def reference(self) -> Path:
        return REFERENCE

    def mannequin(self) -> Path:
        return MANNEQUIN

    def edit(self, image, prompt, count, seed, second=None):
        self.edits.append((image, prompt, count, seed, second))
        return [Path(f"edit{len(self.edits)}_{n}.png") for n in range(count)]

    def ask(self, image, questions, *, framed):
        self.asked.append((image, tuple(questions), framed))
        return [self._answer(image, question.text) for question in questions]

    def _answer(self, image: Path, text: str) -> str:
        for words, answer in self.answers:
            if words in text:
                return answer
        if image.name in self.bad:
            return "NO" if "same colors" in text else "YES"
        return "YES" if "same colors" in text else "NO"


def prompts(tools: FakeTools) -> list[str]:
    return [prompt for _, prompt, *_ in tools.edits]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("A pointed hat, a dress, the boots, NONE", ["pointed hat", "dress", "boots"]),
        ("1. Hat\n- belt; hat\n", ["hat", "belt"]),
        ("NONE", []),
        ("No.", []),
        ("", []),
    ],
)
def test_items_reads_a_list_answer(text, found):
    assert items(text) == found


def test_subject_of_keeps_the_card_subject_or_asks():
    assert subject_of(FakeTools(), WITCH) is WITCH
    asked = FakeTools([("main subject", "red fox | CREATURE")])
    assert subject_of(asked, None) == Subject("fox", Kind.CREATURE)
    assert subject_of(FakeTools([("main subject", "no idea")]), None).kind is Kind.PERSON


def test_plan_item_erases_what_is_not_anatomy_or_a_piece_of_the_part():
    tools = FakeTools(
        [
            ("touch, cover or overlap", "belt, hands, sleeve, staff"),
            ("is the belt a piece", "YES"),
            ("worn on the body", "YES"),
        ]
    )

    plan = plan_item(tools, WITCH, "dress", ["hat", "dress", "boots"], ["Body", "Hat", "Cape"])

    assert plan.erase == ("hat", "boots", "sleeve", "staff", "cape")
    assert plan.worn


def test_plan_item_of_an_object_is_never_worn():
    tools = FakeTools([("worn on the body", "YES")])

    assert not plan_item(tools, CAR, "wheel", [], []).worn


def attempt(tools: FakeTools, repairs=None) -> Attempt:
    def draw(count: int, round_: int, fixes: str) -> list[Path]:
        return tools.edit(REFERENCE, "Keep the hat." + fixes, count, round_)

    def judge(image: Path) -> tuple[str, ...]:
        return (COLOR_PROBLEM,) if image.name in tools.bad else ()

    return Attempt(draw, judge, repairs or {}, "hat")


def test_best_of_redraws_only_the_failed_slot_with_its_fix():
    tools = FakeTools(bad={"edit1_1.png"})
    reports: list[str] = []

    result = best_of(attempt(tools), 2, reports.append)

    assert result == [Path("edit1_0.png"), Path("edit2_0.png")]
    assert tools.edits[1][1:4] == (
        "Keep the hat. The hat keeps exactly the same colors as in image 1.",
        1,
        1,
    )
    assert reports[0] == "Drawing the hat"
    assert "Drawing the hat again" in reports


def test_best_of_keeps_the_first_drawing_when_every_round_fails():
    tools = FakeTools(bad={"edit1_0.png", "edit2_0.png", "edit3_0.png"})

    result = best_of(attempt(tools), 1, lambda message: None)

    assert result == [Path("edit1_0.png")]
    assert len(tools.edits) == part_agent.ROUNDS


def test_best_of_repairs_the_drawing_instead_of_redrawing():
    tools = FakeTools(bad={"edit1_0.png"})

    def repair(image: Path, number: int) -> Path:
        return tools.edit(image, "Clean it.", 1, number)[0]

    result = best_of(attempt(tools, {COLOR_PROBLEM: repair}), 1, lambda message: None)

    assert result == [Path("edit2_0.png")]
    assert tools.edits[1][:2] == (Path("edit1_0.png"), "Clean it.")


def test_a_worn_item_is_checked_for_skin_close_up_and_cleaned():
    tools = FakeTools(
        [("worn on the body", "YES"), ("this character wears", "hat")], bad={"edit1_0.png"}
    )

    result = Drawer(tools, WITCH, ["Dress", "Hat"], 1).draw("Dress", 0, 1, lambda m: None)

    assert result == [Path("edit2_0.png")]
    assert prompts(tools)[0].startswith("Erase the witch from image 1 and keep ONLY the Dress")
    assert prompts(tools)[1].startswith("Image 1 shows a Dress on an invisible witch")
    _, questions, framed = tools.asked[-1]
    assert framed
    assert sum(q.region is not None for q in questions) == len(part_agent.TILES)
    assert [q.text for q in questions if "Is there a hat" in q.text]


def test_a_redrawn_item_is_told_to_erase_what_the_judge_still_saw():
    tools = FakeTools(
        [
            ("this character wears", "belt"),
            ("worn on the body", "NO"),
            ("Is there a belt", "YES"),
        ]
    )

    Drawer(tools, WITCH, ["Staff"], 1).draw("Staff", 0, 1, lambda m: None)

    assert prompts(tools)[1].endswith(
        " The belt must be erased completely and must not appear anywhere."
    )
    assert len(tools.edits) == part_agent.ROUNDS


def test_a_person_body_uses_the_mannequin_and_is_made_bald():
    tools = FakeTools([("any hair on this head", "YES")])

    Drawer(tools, WITCH, ["Body"], 1).draw("Body", 0, 1, lambda m: None)

    assert tools.edits[0][4] == MANNEQUIN
    assert prompts(tools)[1] == BALD_PROMPT


def test_head_and_hair_come_from_one_head_with_its_hair():
    tools = FakeTools()
    drawer = Drawer(tools, WITCH, ["Head", "Hair"], 1)

    drawer.draw("Head", 0, 1, lambda m: None)
    drawer.draw("Hair", 1, 1, lambda m: None)

    texts = prompts(tools)
    assert texts[0].startswith("Show only the head of the witch")
    assert texts[1:] == [BALD_PROMPT, HAIR_PROMPT]
    head = tools.edits[0]
    assert tools.edits[1][0] == tools.edits[2][0] == Path("edit1_0.png")
    assert head[0] == REFERENCE


def test_an_object_main_body_takes_off_the_other_rows():
    tools = FakeTools()

    Drawer(tools, CAR, ["Main body", "Wheels", "Glass"], 1).draw("Main body", 0, 1, lambda m: None)

    assert "remove its wheels, glass completely" in prompts(tools)[0]
    assert not [q for q in tools.asked if "wears" in q[1][0].text]


def test_the_worn_list_is_read_once_per_run():
    tools = FakeTools([("this character wears", "hat, boots")])
    drawer = Drawer(tools, WITCH, ["Hat", "Boots"], 1)

    drawer.draw("Hat", 0, 1, lambda m: None)
    drawer.draw("Boots", 1, 1, lambda m: None)

    worn = [q for _, questions, _ in tools.asked for q in questions if "wears" in q.text]
    assert len(worn) == 1


def test_skin_and_items_weigh_more_than_colour():
    assert part_agent.score((SKIN_PROBLEM,)) > part_agent.score((ITEM_PROBLEM + "x",))
    assert part_agent.score((ITEM_PROBLEM + "x",)) > part_agent.score((COLOR_PROBLEM,))
    assert part_agent.score(()) == 0
