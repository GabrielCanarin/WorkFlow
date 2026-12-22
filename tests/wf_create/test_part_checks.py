from dataclasses import replace
from pathlib import Path

from fake_parts import REFERENCE, FakeTools, run_one

from wf_create.core.part_prompts import (
    COLOR_PROBLEM,
    FINGERS_PROBLEM,
    GONE_PROBLEM,
    ITEM_PROBLEM,
    MISSING_PROBLEM,
    SKIN_PROBLEM,
)
from wf_create.core.parts_graph import Question
from wf_create.runtime.part_agent import MAX_ERASED
from wf_create.runtime.part_checks import ROUNDS, Attempt, Check, Judge, Repair, best_of, score
from wf_create.runtime.part_work import Edit


def attempt(tools: FakeTools, repairs=None) -> Attempt:
    def drawing(count: int, round_: int, fixes: str) -> Edit:
        return Edit(REFERENCE, "Keep the hat." + fixes, count, round_, "Drawing the hat")

    judge = Judge((Check(COLOR_PROBLEM, Question("same colors?"), right=True),))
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
    assert len(tools.edits) == ROUNDS


def test_best_of_repairs_the_drawing_instead_of_redrawing():
    tools = FakeTools(bad={"edit1_0.png"})

    def repair(image: Path, number: int) -> Edit:
        return Edit(image, "Clean it.", 1, number, "Cleaning the hat")

    result = run_one(tools, best_of(attempt(tools, {COLOR_PROBLEM: repair}), 1))

    assert result == [Path("edit2_0.png")]
    assert (tools.edits[1].image, tools.edits[1].prompt) == (Path("edit1_0.png"), "Clean it.")


def two_repairs() -> dict[str, Repair]:
    def repair(prompt: str) -> Repair:
        return lambda image, number: Edit(image, prompt, 1, number, "Cleaning the hat")

    return {ITEM_PROBLEM + "belt": repair("No belt."), ITEM_PROBLEM + "bag": repair("No bag.")}


def two_checks() -> Judge:
    names = ("belt", "bag")
    return Judge(tuple(Check(ITEM_PROBLEM + n, Question(f"Is there a {n}?")) for n in names))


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


def test_skin_and_items_weigh_more_than_colour():
    assert score((SKIN_PROBLEM,)) > score((ITEM_PROBLEM + "x",))
    assert score((ITEM_PROBLEM + "x",)) > score((COLOR_PROBLEM,))
    assert score(()) == 0


def test_a_drawing_without_the_part_is_worse_than_every_other_problem_together():
    left_over = tuple(ITEM_PROBLEM + str(number) for number in range(MAX_ERASED))
    others = (SKIN_PROBLEM, FINGERS_PROBLEM, COLOR_PROBLEM, MISSING_PROBLEM, *left_over)

    assert score((GONE_PROBLEM,)) > score(others)
