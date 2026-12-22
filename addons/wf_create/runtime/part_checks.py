# How a drawing of a part is checked and set right: the judge asks the vision model a fixed menu of
# questions, a problem with a repair is fixed by a second edit of the drawing, and one without is
# drawn again with a sentence against it. The drawing with the fewest problems stays.
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..core.part_prompts import (
    FINGERS_PROBLEM,
    GONE_PROBLEM,
    HAIR_PROBLEM,
    ITEM_PROBLEM,
    SKIN_PROBLEM,
    fix_sentence,
)
from ..core.parts_graph import Question
from .part_work import Ask, Edit, Request, yes

ROUNDS = 3
_GONE = 100


@dataclass(frozen=True)
class Check:
    # A question about a drawing and the problem its answer shows: YES shows it, or NO when the
    # question is whether something is right.
    problem: str
    question: Question
    right: bool = False

    def finds(self, answer: str) -> bool:
        return yes(answer) != self.right


@dataclass(frozen=True)
class Judge:
    checks: tuple[Check, ...]

    def ask(self, image: Path) -> Ask:
        return Ask(image, tuple(check.question for check in self.checks), framed=True)

    def problems(self, answers: Sequence[str]) -> tuple[str, ...]:
        said = zip(self.checks, answers, strict=True)
        return tuple(dict.fromkeys(check.problem for check, answer in said if check.finds(answer)))


def score(problems: Sequence[str]) -> int:
    # A drawing with the part gone weighs more than every other problem together: a cleanup that
    # wiped a thin bracelet left nothing to find fault with, and the blank picture won (real PC
    # test).
    weights = {SKIN_PROBLEM: 3, FINGERS_PROBLEM: 3, HAIR_PROBLEM: 3, GONE_PROBLEM: _GONE}
    return sum(weights.get(p, 2 if p.startswith(ITEM_PROBLEM) else 1) for p in problems)


Repair = Callable[[Path, int], Edit]


@dataclass(frozen=True)
class Attempt:
    # How to draw: count and round give the images; the fixes are the sentences learned so far.
    draw: Callable[[int, int, str], Edit]
    judge: Judge | None
    part: str
    # A problem fixed by editing the drawing itself (skin, hair), with the edit that fixes it.
    repairs: dict[str, Repair] = field(default_factory=dict)
    # How many times a failed drawing is drawn in all, and which problems are worth another
    # drawing: None means any.
    rounds: int = ROUNDS
    redrawn: frozenset[str] | None = None
    # The part is drawn alone from the picture, so what the judge sees in it may be the part.
    alone: bool = False


class _Lookalikes:
    # An item alone can look like another row: a bracelet is a gold ring, no eraser can take that
    # off, and it was drawn and erased three times over (real PC test). So a thing whose eraser
    # wiped the item, or that outlived its eraser and shows in two drawings, is the item itself.
    def __init__(self) -> None:
        self._drawn: Counter[str] = Counter()
        self._stuck: set[str] = set()
        self._itself: set[str] = set()

    def drawn(self, problems: Sequence[str]) -> None:
        self._drawn.update(problems)

    def erased(self, problem: str, left: Sequence[str]) -> None:
        if GONE_PROBLEM in left:
            self._itself.add(problem)
        elif problem in left:
            self._stuck.add(problem)

    def real(self, problems: Sequence[str]) -> tuple[str, ...]:
        return tuple(problem for problem in problems if not self._is_item(problem))

    def _is_item(self, problem: str) -> bool:
        if not problem.startswith(ITEM_PROBLEM):
            return False
        return problem in self._itself or (problem in self._stuck and self._drawn[problem] > 1)


# A drawing and what the judge found wrong with it.
Checked = tuple[Path, tuple[str, ...]]


class _Checks:
    # The checks and repairs of one part's drawings, with what they learned about the part.
    def __init__(self, attempt: Attempt) -> None:
        self.attempt = attempt
        self.lookalikes = _Lookalikes()

    def problems(self, checked: Checked) -> tuple[str, ...]:
        return self.lookalikes.real(checked[1]) if self.attempt.alone else checked[1]

    def score(self, checked: Checked) -> int:
        return score(self.problems(checked))

    def worth_drawing(self, checked: Checked) -> list[str]:
        redrawn = self.attempt.redrawn
        return [p for p in self.problems(checked) if redrawn is None or p in redrawn]

    def run(self, images: list[Path]) -> Generator[Request, object, list[Checked]]:
        # Checks fresh drawings and repairs what has a repair, each once per drawing.
        judge = self.attempt.judge
        if judge is None:
            return [(image, ()) for image in images]
        answers = yield [judge.ask(image) for image in images]
        checked = [
            (image, judge.problems(said)) for image, said in zip(images, answers, strict=True)
        ]
        for _, problems in checked:
            self.lookalikes.drawn(problems)
        tried: list[set[str]] = [set() for _ in images]
        while steps := self._steps(checked, tried):
            stages = yield from self._repaired(checked, steps)
            judged = yield from _judged(judge, stages)
            for index, trials in judged.items():
                if GONE_PROBLEM in checked[index][1]:
                    # The drawing never had the item, so its repairs say nothing about it.
                    tried[index].update(steps[index])
                else:
                    self._learn(steps[index], trials, tried[index])
                checked[index] = min((checked[index], *trials), key=self.score)
        return checked

    def _steps(self, checked: list[Checked], tried: list[set[str]]) -> dict[int, list[str]]:
        # The repairs each drawing still needs. Fingers wait for the skin cleanup, which mostly
        # takes them too: erased from a glove that has none left, they could take its own.
        steps = {}
        for index, drawing in enumerate(checked):
            found = self.problems(drawing)
            wanted = [p for p in self.attempt.repairs if p in found and p not in tried[index]]
            if SKIN_PROBLEM in wanted and FINGERS_PROBLEM in wanted:
                wanted.remove(FINGERS_PROBLEM)
            if wanted:
                steps[index] = wanted
        return steps

    def _repaired(
        self, checked: list[Checked], steps: dict[int, list[str]]
    ) -> Generator[Request, object, dict[int, list[Path]]]:
        # Every repair of a drawing on top of the one before, with no check in between: each one
        # swaps both models and asks everything again, as long as the repair itself (real PC test).
        stages = {index: [checked[index][0]] for index in steps}
        for step in range(max(len(wanted) for wanted in steps.values())):
            batch = [index for index, wanted in steps.items() if step < len(wanted)]
            drawn = yield [
                self.attempt.repairs[steps[index][step]](stages[index][-1], index)
                for index in batch
            ]
            for index, images in zip(batch, drawn, strict=True):
                stages[index].append(images[0])
        return {index: images[1:] for index, images in stages.items()}

    def _learn(self, wanted: list[str], trials: list[Checked], tried: set[str]) -> None:
        # With one trial for several repairs the last one came out clean: nothing is left to try.
        for problem, (_, problems) in zip(wanted, trials, strict=False):
            tried.add(problem)
            self.lookalikes.erased(problem, problems)
            if GONE_PROBLEM in problems:
                # The repairs after it worked on an empty picture, so they are still to try.
                return


def _judged(
    judge: Judge, stages: dict[int, list[Path]]
) -> Generator[Request, object, dict[int, list[Checked]]]:
    # The last repair of each drawing first: when nothing is wrong with it, the ones before it do
    # not matter.
    answers = yield [judge.ask(images[-1]) for images in stages.values()]
    judged = {
        index: [(images[-1], judge.problems(said))]
        for (index, images), said in zip(stages.items(), answers, strict=True)
    }
    unclear = [index for index, [(_, problems)] in judged.items() if problems]
    earlier = {index: stages[index][:-1] for index in unclear if len(stages[index]) > 1}
    if earlier:
        answers = yield [judge.ask(image) for images in earlier.values() for image in images]
        said = iter(answers)
        for index, images in earlier.items():
            before = [(image, judge.problems(next(said))) for image in images]
            judged[index] = before + judged[index]
    return judged


def best_of(attempt: Attempt, count: int) -> Generator[Request, object, list[Path]]:
    # Draws count images, then draws again only the ones the judge failed, with the fixes for what
    # it found, keeping whichever drawing of each slot has the fewest problems.
    checks = _Checks(attempt)
    (drawn,) = yield [attempt.draw(count, 0, "")]
    slots = yield from checks.run(drawn)
    for round_ in range(1, attempt.rounds):
        failed = [index for index, slot in enumerate(slots) if checks.worth_drawing(slot)]
        if not failed:
            break
        found = {p for index in failed for p in checks.worth_drawing(slots[index])}
        fixes = "".join(
            sorted(fix_sentence(p, attempt.part) for p in found if p not in attempt.repairs)
        )
        (again_drawn,) = yield [attempt.draw(len(failed), round_, fixes)]
        again = yield from checks.run(again_drawn)
        for index, trial in zip(failed, again, strict=False):
            slots[index] = min((slots[index], trial), key=checks.score)
    return [image for image, _ in slots]
