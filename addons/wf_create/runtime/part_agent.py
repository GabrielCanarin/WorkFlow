# The Parts card's loop: the vision model reads the image, the editor draws each part, the vision
# model checks every drawing against a fixed menu of problems, and each problem has one fix (a
# sentence for the next drawing, or a second edit of the drawing itself). The engine work goes
# through the Tools passed in, so the loop is tested without an engine.
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..core.part_prompts import (
    ANATOMY,
    BALD_PROMPT,
    COLOR_PROBLEM,
    COVERED_PROBLEM,
    COVERED_QUESTION,
    DRESSED_PROBLEM,
    DRESSED_QUESTION,
    FACE_QUESTION,
    HAIR_PROBLEM,
    HAIR_PROMPT,
    HAIR_QUESTION,
    ITEM_PROBLEM,
    MISSING_PROBLEM,
    SKIN_PROBLEM,
    SUBJECT_QUESTION,
    WORN_QUESTION,
    Kind,
    Role,
    Subject,
    body_prompt,
    cleanup_prompt,
    color_question,
    fix_sentence,
    head_prompt,
    item_prompt,
    item_question,
    missing_question,
    near_question,
    parse_subject,
    part_role,
    piece_of_question,
    plain_name,
    skin_question,
    worn_question,
)
from ..core.parts_graph import CHECK_SIZE, Question

ROUNDS = 3
MAX_ERASED = 10
_ASKED_ITEMS = 8
# The judge's close-ups: a 3 x 3 grid of overlapping squares over the framed drawing.
_TILE = 400
_STEP = 280
TILES = tuple((x * _STEP, y * _STEP, _TILE, _TILE) for y in range(3) for x in range(3))
_TOP = (0, 0, CHECK_SIZE, 380)
_LIST_SPLIT = re.compile(r"[,\n;]")
_LIST_MARK = re.compile(r"^[\s\-*•\d.)]+")
_ARTICLE = re.compile(r"^(?:a|an|the|her|his|its|their)\s+")
_MAX_ITEM_LENGTH = 40
_NOTHING = frozenset(["none", "no", "nothing", "n/a"])


class Tools(Protocol):
    def reference(self) -> Path: ...

    def edit(
        self, image: Path, prompt: str, count: int, seed: int, second: Path | None = None
    ) -> list[Path]: ...

    def ask(self, image: Path, questions: Sequence[Question], *, framed: bool) -> list[str]: ...

    def mannequin(self) -> Path: ...


@dataclass(frozen=True)
class Plan:
    subject: Subject
    erase: tuple[str, ...]
    worn: bool


Judge = Callable[[Path], tuple[str, ...]]
Repair = Callable[[Path, int], Path]


def yes(answer: str) -> bool:
    return answer.strip().upper().startswith("YES")


def items(text: str) -> list[str]:
    found: list[str] = []
    for raw in _LIST_SPLIT.split(text or ""):
        item = _ARTICLE.sub("", _LIST_MARK.sub("", raw).strip(" .").lower())
        if item and item not in _NOTHING and item not in found and len(item) < _MAX_ITEM_LENGTH:
            found.append(item)
    return found


def subject_of(tools: Tools, given: Subject | None) -> Subject:
    if given is not None:
        return given
    (answer,) = tools.ask(tools.reference(), [Question(SUBJECT_QUESTION, tokens=24)], framed=False)
    return parse_subject(answer) or Subject("character", Kind.PERSON)


def worn_list(tools: Tools, subject: Subject) -> list[str]:
    if subject.kind is Kind.OBJECT:
        return []
    (answer,) = tools.ask(tools.reference(), [Question(WORN_QUESTION, tokens=90)], framed=False)
    return items(answer)


def plan_item(
    tools: Tools, subject: Subject, part: str, seen: Sequence[str], known: Sequence[str]
) -> Plan:
    # What to erase: everything worn or held, what touches the part and the card's other rows,
    # less anatomy and anything the vision model calls a piece of the part itself (the armor's
    # breastplate, the dress's belt).
    reference = tools.reference()
    near, worn = tools.ask(
        reference,
        [Question(near_question(part), tokens=60), Question(worn_question(part))],
        framed=False,
    )
    words = set(part.lower().split())
    others = [name.lower() for name in known if part_role(name) is Role.ITEM]
    candidates = []
    for item in [*seen, *items(near), *others]:
        if item.split()[-1] in ANATOMY or words & set(item.split()) or item in candidates:
            continue
        candidates.append(item)
    candidates = candidates[:MAX_ERASED]
    if candidates:
        answers = tools.ask(
            reference,
            [Question(piece_of_question(item, part)) for item in candidates],
            framed=False,
        )
        candidates = [
            item for item, answer in zip(candidates, answers, strict=True) if not yes(answer)
        ]
    wearable = subject.kind is not Kind.OBJECT and yes(worn)
    return Plan(subject, tuple(candidates), wearable)


def item_judge(tools: Tools, plan: Plan, part: str) -> Judge:
    questions = [Question(skin_question(part), tile) for tile in TILES] if plan.worn else []
    tags = [SKIN_PROBLEM] * len(questions)
    for item in plan.erase[:_ASKED_ITEMS]:
        questions.append(Question(item_question(item)))
        tags.append(ITEM_PROBLEM + item)
    questions += [
        Question(color_question(part), paired=True),
        Question(missing_question(part), paired=True),
    ]
    tags += [COLOR_PROBLEM, MISSING_PROBLEM]
    # The color question asks if it is the same, the others if something is wrong.
    flipped = {COLOR_PROBLEM}
    return _judge(tools, questions, tags, flipped)


def _judge(tools: Tools, questions: list[Question], tags: list[str], flipped: set[str]) -> Judge:
    def judge(image: Path) -> tuple[str, ...]:
        answers = tools.ask(image, questions, framed=True)
        problems: list[str] = []
        for tag, answer in zip(tags, answers, strict=True):
            if yes(answer) != (tag in flipped) and tag not in problems:
                problems.append(tag)
        return tuple(problems)

    return judge


def score(problems: Sequence[str]) -> int:
    weights = {SKIN_PROBLEM: 3, HAIR_PROBLEM: 3}
    return sum(weights.get(p, 2 if p.startswith(ITEM_PROBLEM) else 1) for p in problems)


@dataclass(frozen=True)
class Attempt:
    # How to draw: count and round give the images; the fixes are the sentences learned so far.
    draw: Callable[[int, int, str], list[Path]]
    judge: Judge
    # A problem fixed by editing the drawing itself (skin, hair), with the edit that fixes it.
    repairs: dict[str, Repair]
    part: str


def best_of(attempt: Attempt, count: int, report: Callable[[str], None]) -> list[Path]:
    # Draws count images, then draws again only the ones the judge failed, with the fixes for what
    # it found, keeping whichever drawing of each slot has the fewest problems.
    report(f"Drawing the {attempt.part}")
    slots = _checked(attempt, attempt.draw(count, 0, ""), report)
    for round_ in range(1, ROUNDS):
        failed = [index for index, (_, problems) in enumerate(slots) if problems]
        if not failed:
            break
        found = {p for index in failed for p in slots[index][1] if p not in attempt.repairs}
        fixes = "".join(sorted(fix_sentence(p, attempt.part) for p in found))
        report(f"Drawing the {attempt.part} again")
        again = _checked(attempt, attempt.draw(len(failed), round_, fixes), report)
        for index, trial in zip(failed, again, strict=False):
            if score(trial[1]) < score(slots[index][1]):
                slots[index] = trial
    return [image for image, _ in slots]


def _checked(
    attempt: Attempt, images: list[Path], report: Callable[[str], None]
) -> list[tuple[Path, tuple[str, ...]]]:
    report(f"Checking the {attempt.part}")
    checked = []
    for number, drawn in enumerate(images):
        image, problems = drawn, attempt.judge(drawn)
        for problem, repair in attempt.repairs.items():
            if problem not in problems:
                continue
            report(f"Cleaning the {attempt.part}")
            fixed = repair(image, number)
            fixed_problems = attempt.judge(fixed)
            if score(fixed_problems) < score(problems):
                image, problems = fixed, fixed_problems
        checked.append((image, problems))
    return checked


class Drawer:
    # One Parts run: the subject and its worn list are read once, the head once for head and hair.
    def __init__(
        self, tools: Tools, subject: Subject | None, known: Sequence[str], seed: int
    ) -> None:
        self.tools = tools
        self.subject = subject_of(tools, subject)
        self.known = tuple(known)
        self.seed = seed
        self._seen: list[str] | None = None
        self._head: Path | None = None

    def draw(self, name: str, index: int, count: int, report: Callable[[str], None]) -> list[Path]:
        part = plain_name(name)
        role = part_role(name)
        seed = self.seed + 100 * index
        if self.subject.kind is not Kind.OBJECT and role is Role.HEAD:
            return best_of(self._bald_head(part, seed, report), count, report)
        if self.subject.kind is not Kind.OBJECT and role is Role.HAIR:
            return best_of(self._hair(part, seed, report), count, report)
        if role is Role.BODY:
            return best_of(self._body(part, seed), count, report)
        return best_of(self._item(part, seed), count, report)

    def _seen_items(self) -> list[str]:
        if self._seen is None:
            self._seen = worn_list(self.tools, self.subject)
        return self._seen

    def _draws(
        self, image: Path, prompt: str, seed: int, second: Path | None = None
    ) -> Callable[[int, int, str], list[Path]]:
        def draw(count: int, round_: int, fixes: str) -> list[Path]:
            return self.tools.edit(image, prompt + fixes, count, seed + 13 * round_, second)

        return draw

    def _edit_one(self, prompt: str, seed: int) -> Repair:
        def repair(image: Path, number: int) -> Path:
            return self.tools.edit(image, prompt, 1, seed + number)[0]

        return repair

    def _item(self, part: str, seed: int) -> Attempt:
        plan = plan_item(self.tools, self.subject, part, self._seen_items(), self.known)
        prompt = item_prompt(self.subject, part, plan.erase, plan.worn)
        repairs = (
            {SKIN_PROBLEM: self._edit_one(cleanup_prompt(self.subject, part), seed + 50)}
            if plan.worn
            else {}
        )
        return Attempt(
            self._draws(self.tools.reference(), prompt, seed),
            item_judge(self.tools, plan, part),
            repairs,
            part,
        )

    def _body(self, part: str, seed: int) -> Attempt:
        if self.subject.kind is Kind.OBJECT:
            pieces = tuple(name.lower() for name in self.known if part_role(name) is Role.ITEM)
            plan = Plan(self.subject, pieces, worn=False)
            questions = [Question(item_question(item)) for item in pieces[:_ASKED_ITEMS]]
            tags = [ITEM_PROBLEM + item for item in pieces[:_ASKED_ITEMS]]
            judge = _judge(self.tools, questions, tags, set()) if questions else _no_problems
            prompt = body_prompt(self.subject, plan.erase)
            return Attempt(self._draws(self.tools.reference(), prompt, seed), judge, {}, part)
        erase = tuple(self._seen_items()[:MAX_ERASED])
        prompt = body_prompt(self.subject, erase)
        questions = [Question(DRESSED_QUESTION)]
        tags = [DRESSED_PROBLEM]
        repairs: dict[str, Repair] = {}
        second = None
        if self.subject.kind is Kind.PERSON:
            # The mannequin shapes a person's body; the bald edit then takes off the hair the
            # editor keeps on it (real PC tests).
            second = self.tools.mannequin()
            questions.append(Question(HAIR_QUESTION, _TOP))
            tags.append(HAIR_PROBLEM)
            repairs[HAIR_PROBLEM] = self._edit_one(BALD_PROMPT, seed + 50)
        judge = _judge(self.tools, questions, tags, set())
        return Attempt(
            self._draws(self.tools.reference(), prompt, seed, second), judge, repairs, part
        )

    def _head_with_hair(self, seed: int, report: Callable[[str], None]) -> Path:
        if self._head is None:
            report("Drawing the head")
            attempt = Attempt(
                self._draws(self.tools.reference(), head_prompt(self.subject), seed),
                _judge(self.tools, [Question(COVERED_QUESTION)], [COVERED_PROBLEM], set()),
                {},
                "head",
            )
            self._head = best_of(attempt, 1, report)[0]
        return self._head

    def _bald_head(self, part: str, seed: int, report: Callable[[str], None]) -> Attempt:
        head = self._head_with_hair(seed + 70, report)
        judge = _judge(self.tools, [Question(HAIR_QUESTION, _TOP)], [HAIR_PROBLEM], set())
        return Attempt(self._draws(head, BALD_PROMPT, seed), judge, {}, part)

    def _hair(self, part: str, seed: int, report: Callable[[str], None]) -> Attempt:
        head = self._head_with_hair(seed + 70, report)
        questions = [Question(FACE_QUESTION, tile) for tile in TILES]
        judge = _judge(self.tools, questions, [SKIN_PROBLEM] * len(questions), set())
        return Attempt(self._draws(head, HAIR_PROMPT, seed), judge, {}, part)


def _no_problems(image: Path) -> tuple[str, ...]:
    return ()
