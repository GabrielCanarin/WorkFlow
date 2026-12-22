# The Parts card's loop: the vision model reads the image, SAM cuts each part it finds out of the
# picture, the editor completes the cut-out (or draws the part when there is none), the vision
# model checks every drawing against a fixed menu of problems, and each problem has one fix (a
# sentence for the next drawing, or a second edit of the drawing itself). Each part is a generator
# that yields the engine work it needs next; the scheduler runs the waiting work of all parts as
# one batch of drawings or one batch of questions, so the editor and the vision model each load
# once per step instead of once per part. The engine sits behind Tools, so the loop is tested
# without one.
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Protocol

from ..core.cutout import EVERY, Spot, find_spot, in_front, in_pieces
from ..core.masks import Mask
from ..core.part_prompts import (
    ANATOMY,
    BALD_PROMPT,
    BROKEN_PROBLEM,
    COLOR_PROBLEM,
    COVERED_PROBLEM,
    COVERED_QUESTION,
    DRESSED_PROBLEM,
    DRESSED_QUESTION,
    FACE_QUESTION,
    FINGERS_PROBLEM,
    GONE_PROBLEM,
    HAIR_PROBLEM,
    HAIR_PROMPT,
    HAIR_QUESTION,
    ITEM_PROBLEM,
    MISSING_PROBLEM,
    SKIN_COLOR_QUESTION,
    SKIN_PROBLEM,
    SUBJECT_QUESTION,
    WIG_PROMPT,
    WORN_QUESTION,
    Kind,
    Role,
    Subject,
    better_side_question,
    body_prompt,
    broken_question,
    clean_prompt,
    cleanup_prompt,
    color_question,
    complete_prompt,
    copies_question,
    distinct,
    erase_prompt,
    figure_hair_prompt,
    fingers_question,
    fix_sentence,
    head_prompt,
    item_prompt,
    item_question,
    keep_one_prompt,
    locate_question,
    mend_prompt,
    missing_question,
    near_question,
    own_anatomy,
    parse_items,
    parse_subject,
    part_role,
    piece_of_question,
    plain_name,
    product_prompt,
    shape_question,
    shape_word,
    shown_question,
    singular,
    skin_color,
    skin_question,
    uncover_prompt,
    worn_question,
)
from ..core.parts_graph import CHECK_SIZE, ITEM_SIZE, PART_SIZE, Question
from ..core.zoom import Region, close_up, reaches_below, shows_small

ROUNDS = 3
MAX_ERASED = 10
_BOX_TOKENS = 40
_WORD_TOKENS = 6
# Room around a part in its close-up. The head's stays tight: with the shoulders in it, a masked
# boy's head came back with a suit (real PC test).
_ITEM_MARGIN = 1.6
_HEAD_MARGIN = 1.4
# Hair this many times as tall as the head counts as long.
_LONG_HAIR = 2.0
_ASKED_ITEMS = 8
# Another part this close to a cut-out, in pixels of the small masks, touches it.
_TOUCHING = 2
_GONE = 100
# The judge's close-ups: a 3 x 3 grid of overlapping squares over the framed drawing.
_TILE = 400
_STEP = 280
TILES = tuple((x * _STEP, y * _STEP, _TILE, _TILE) for y in range(3) for x in range(3))
_TOP = (0, 0, CHECK_SIZE, 380)
# How much of a part completed around its locked pixels is drawn again at the end. At 0.65 the
# seams, stair-steps and specks where its own pixels met the drawn ones went away in most tries
# and every shape and print stayed; 0.35 left them and 0.5 left specks in hair (real PC tests).
CLEAN_DENOISE = 0.65
# The same for a worn part, whose tears go too. At 0.65 the notches in the brim of a witch's hat
# stayed; drawn from nothing, her dress lost the slit in its skirt in 1 of 3 tries (real PC
# tests).
MEND_DENOISE = 0.8
# Over this share of narrow cuts where the editor drew, a mended part is mended this many times
# more, with another seed: the brim of the hat had 0.09 to 0.18% where its notches stayed and none
# where they went, and the frayed hem of a dress 0.04 to 0.06% (real PC tests).
_TORN_SHARE = 0.0007
_MORE_MENDS = 2


class Tools(Protocol):
    def reference(self) -> Path: ...

    # One result per request, in order: each drawing's images, each picture's answers.
    def edit(self, edits: Sequence["Edit"]) -> list[list[Path]]: ...

    def ask(self, asks: Sequence["Ask"]) -> list[list[str]]: ...

    # Each named part as SAM marks it in the reference, or None, and the picture that is white
    # over every part it marked.
    def locate(self, names: Sequence[str]) -> tuple[list["Found | None"], Path]: ...

    # One cut-out per request, or None when nothing of the part was left to cut.
    def cut(self, cuts: Sequence["Cut"]) -> list["Cutout | None"]: ...

    # How much of the part in a drawing its narrow cuts would fill, less those in its own pixels.
    def slits(self, image: Path, own: "Own | None") -> float: ...


@dataclass(frozen=True)
class Own:
    # The part as the picture has it, on white, and a picture that is white where the finished
    # drawing shows it, which is also small enough to compare here.
    picture: Path
    mask: Path
    kept: Mask


@dataclass(frozen=True)
class Edit:
    image: Path
    prompt: str
    count: int
    seed: int
    label: str
    second: Path | None = None
    size: int = PART_SIZE
    region: Region | None = None
    # A picture that is black where image 1 stays exactly as it is and white where it is drawn.
    lock: Path | None = None
    # Below 1, image 1 is drawn again from itself instead of from nothing.
    denoise: float = 1.0
    # The part's own pixels, put back over the drawing.
    own: Own | None = None


@dataclass(frozen=True)
class Found:
    spot: Spot
    # The masks of the part's best copy and of all of its copies, over the reference, and the
    # same two small enough to compare here.
    one: Path
    every: Path
    small_one: Mask
    small_every: Mask


@dataclass(frozen=True)
class Cut:
    name: str
    region: Region
    own: Path
    # The masks of the parts in front of this one, taken off it.
    others: tuple[Path, ...]
    # The editor may draw anywhere around the part instead of only close to it.
    free: bool = False
    # The part is in pieces: own holds every one of them, and so must its outline on the close-up.
    every: bool = False


@dataclass(frozen=True)
class Cutout:
    image: Path
    # Two pictures that keep the part's own pixels: one lets the editor draw only close to them,
    # the other anywhere around them.
    lock: Path
    loose: Path
    # Most of the part is behind something else, so the editor has to be told its shape.
    hidden: bool = False
    # None for a hidden part: drawn anywhere, it may not meet the little of it that shows.
    own: Own | None = None


@dataclass(frozen=True)
class Ask:
    image: Path
    questions: tuple[Question, ...]
    framed: bool


@dataclass(frozen=True)
class Wait:
    # Another task's result, such as the head that both the bald head and the hair start from.
    task: str


Request = list[Edit] | list[Ask] | Wait
Task = Generator[Request, object, list[Path]]


@dataclass(frozen=True)
class Plan:
    erase: tuple[str, ...]
    worn: bool
    region: Region | None = None
    shape: str = ""
    # Too small in the picture to compare a drawing with.
    small: bool = False
    # Torn or full of holes in the picture itself, like ripped jeans.
    ripped: bool = False


def yes(answer: str) -> bool:
    return answer.strip().upper().startswith("YES")


def read_subject(tools: Tools, given: Subject | None) -> tuple[Subject, list[str]]:
    # The subject (unless the card knows it) and everything it wears, in one question batch.
    questions = [Question(WORN_QUESTION, tokens=90)]
    if given is None:
        questions.insert(0, Question(SUBJECT_QUESTION, tokens=24))
    (answers,) = tools.ask([Ask(tools.reference(), tuple(questions), framed=False)])
    subject = given or parse_subject(answers[0]) or Subject("character", Kind.PERSON)
    seen = parse_items(answers[-1]) if subject.kind is not Kind.OBJECT else []
    return subject, seen


def plan_item(
    reference: Path, subject: Subject, part: str, seen: Sequence[str], known: Sequence[str]
) -> Generator[Request, object, Plan]:
    # What to erase: everything worn or held, what touches the part and the card's other rows,
    # less anatomy and anything the vision model calls a piece of the part itself (the armor's
    # breastplate, the dress's belt).
    ((near, worn, box),) = yield [
        Ask(
            reference,
            (
                Question(near_question(part), tokens=60),
                Question(worn_question(part)),
                Question(locate_question(part), tokens=_BOX_TOKENS),
            ),
            False,
        )
    ]
    words = set(part.lower().split())
    candidates = distinct(
        item
        for item in [*seen, *parse_items(near), *_item_rows(known)]
        if item.split()[-1] not in ANATOMY and not words & set(item.split())
    )[:MAX_ERASED]
    if candidates:
        (answers,) = yield [
            Ask(
                reference,
                tuple(Question(piece_of_question(item, part)) for item in candidates),
                False,
            )
        ]
        candidates = [
            item for item, answer in zip(candidates, answers, strict=True) if not yes(answer)
        ]
    region = close_up(box, PART_SIZE, _ITEM_MARGIN)
    worn_ = _can_be_worn(subject, part) and yes(worn)
    return Plan(tuple(candidates), worn_, region, small=shows_small(box))


def plan_cut(  # noqa: PLR0913 - the picture, the part, the rows beside it and where it is
    reference: Path,
    subject: Subject,
    part: str,
    rows: Sequence[str],
    region: Region,
    *,
    hidden: bool,
) -> Generator[Request, object, Plan]:
    # A cut-out is not drawn by erasing what is around it, so its plan only asks whether it is
    # worn, for its lining, and whether it is torn already: ripped jeans were called broken in
    # every drawing and drawn again for nothing (real PC test). A mostly hidden one is asked for
    # its shape too. The rows beside it are asked about afterwards, in case the editor drew one.
    questions = []
    wearable = _can_be_worn(subject, part)
    if wearable:
        x, y, side = region
        questions += [
            Question(worn_question(part)),
            Question(broken_question(part), (x, y, side, side)),
        ]
    if hidden:
        questions.append(Question(shape_question(subject, part), tokens=_WORD_TOKENS))
    answers: list[str] = []
    if questions:
        (answers,) = yield [Ask(reference, tuple(questions), False)]
    worn, ripped = (yes(answer) for answer in answers[:2]) if wearable else (False, False)
    words = set(part.lower().split())
    erase = tuple(item for item in distinct(_item_rows(rows)) if not words & set(item.split()))
    named = shape_word(answers[-1]) if hidden else ""
    return Plan(erase[:MAX_ERASED], worn, shape=named, ripped=ripped)


def _item_rows(known: Sequence[str]) -> list[str]:
    return [name.lower() for name in known if part_role(name) is Role.ITEM]


def _can_be_worn(subject: Subject, part: str) -> bool:
    # Wings and tails are grown, whatever the vision model says: drawn as worn, an angel's white
    # wings came back dark from the "dark inside lining" sentence (real PC test).
    return subject.kind is not Kind.OBJECT and part.lower().split()[-1] not in ANATOMY


@dataclass(frozen=True)
class Judge:
    questions: tuple[Question, ...]
    tags: tuple[str, ...]
    # Tags whose question asks if something is right (the same colors) rather than wrong.
    flipped: frozenset[str] = frozenset()

    def ask(self, image: Path) -> Ask:
        return Ask(image, self.questions, framed=True)

    def problems(self, answers: Sequence[str]) -> tuple[str, ...]:
        found: list[str] = []
        for tag, answer in zip(self.tags, answers, strict=True):
            if yes(answer) != (tag in self.flipped) and tag not in found:
                found.append(tag)
        return tuple(found)


def _item_checks(items: Sequence[str]) -> tuple[list[Question], list[str]]:
    # One question per item row a drawing may still show, tagged so its eraser fixes just that.
    return [Question(item_question(item)) for item in items], [
        ITEM_PROBLEM + item for item in items
    ]


def item_judge(plan: Plan, part: str, *, compared: bool) -> Judge | None:
    # A cut-out holds the part's own pixels, so it is not compared with the picture again: only
    # what the editor may have added is asked, and with nothing to ask there is no judge.
    questions = [Question(skin_question(part), tile) for tile in TILES] if plan.worn else []
    tags = [SKIN_PROBLEM] * len(questions)
    if plan.worn:
        questions.append(Question(fingers_question(part)))
        tags.append(FINGERS_PROBLEM)
    if plan.worn and not compared and not plan.ripped:
        questions.append(Question(broken_question(part)))
        tags.append(BROKEN_PROBLEM)
    checks, checked = _item_checks(plan.erase[:_ASKED_ITEMS])
    questions += checks
    tags += checked
    if compared:
        questions.append(Question(shown_question(part)))
        tags.append(GONE_PROBLEM)
    if compared and not plan.small:
        # Beside the whole subject a bracelet was a few pixels wide: every drawing of it had the
        # wrong colors, and all three rounds were spent on it (real PC test).
        questions += [
            Question(color_question(part), paired=True),
            Question(missing_question(part), paired=True),
        ]
        tags += [COLOR_PROBLEM, MISSING_PROBLEM]
    if not questions:
        return None
    return Judge(tuple(questions), tuple(tags), frozenset({GONE_PROBLEM, COLOR_PROBLEM}))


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
    # How many times a failed drawing is drawn in all, and the only problems worth another
    # drawing when it is not any of them.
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


def one_each(part: str, images: list[Path], seed: int) -> Generator[Request, object, list[Path]]:
    # An item drawn as a pair or set (boots, ears, wings) comes back as one: the vision model
    # picks the more complete copy and the editor erases the others.
    one = singular(part)
    questions = (Question(copies_question(one)), Question(better_side_question(one), tokens=4))
    answers = yield [Ask(image, questions, framed=False) for image in images]
    pairs = [
        (index, "right" if "RIGHT" in said[1].upper() else "left")
        for index, said in enumerate(answers)
        if yes(said[0])
    ]
    if not pairs:
        return images
    kept = yield [
        Edit(
            images[index],
            keep_one_prompt(one, side),
            1,
            seed + index,
            f"Keeping one {one}",
            size=ITEM_SIZE,
        )
        for index, side in pairs
    ]
    result = list(images)
    for (index, _), drawn in zip(pairs, kept, strict=True):
        result[index] = drawn[0]
    return result


def finished(
    part: str, images: list[Path], seed: int, prompt: str, denoise: float = 1.0
) -> Generator[Request, object, list[Path]]:
    # The last drawing of a part completed around its locked pixels: the whole picture drawn again
    # unlocked, so its own pixels and the drawn ones become one picture.
    label = f"Finishing the {part}"
    drawn = yield [
        Edit(image, prompt, 1, seed + index, label, size=ITEM_SIZE, denoise=denoise)
        for index, image in enumerate(images)
    ]
    return [images[0] for images in drawn]


HEAD_TASK = "head with hair"


def part_key(name: str, index: int) -> str:
    # Two rows may share a name; the index keeps their tasks apart.
    return f"{name}#{index}"


class Drawer:
    # One Parts run: the subject and its worn list are read once, the head once for head and hair.
    def __init__(
        self, tools: Tools, subject: Subject | None, known: Sequence[str], seed: int
    ) -> None:
        self.tools = tools
        self.reference = tools.reference()
        self.subject, self.seen = read_subject(tools, subject)
        self.known = tuple(known)
        self.items = tuple(_item_rows(known))
        self.seed = seed
        self.living = self.subject.kind is not Kind.OBJECT
        # Every part SAM marked in the picture, and white over every piece of an object it did.
        self.marks: dict[str, Found] = {}
        self.shell: Path | None = None

    def tasks(self, names: Sequence[str], count: int) -> dict[str, Task]:
        # One task per part, keyed by part_key, plus the shared head when a part starts from it.
        roles = [part_role(name) for name in names]
        keys = [part_key(name, index) for index, name in enumerate(names)]
        cutouts = self._cut_out(names, roles, keys)
        tasks: dict[str, Task] = {}
        from_head = (
            role is Role.HEAD or (role is Role.HAIR and key not in cutouts)
            for role, key in zip(roles, keys, strict=True)
        )
        if self.living and any(from_head):
            tasks[HEAD_TASK] = self._head_with_hair(self.seed + 70)
        for index, (name, role, key) in enumerate(zip(names, roles, keys, strict=True)):
            part = plain_name(name)
            seed = self.seed + 100 * index
            if self.living and role is Role.HEAD:
                tasks[key] = self._from_head(part, BALD_PROMPT, _bald_judge(), seed, count)
            elif self.living and role is Role.HAIR:
                tasks[key] = self._hair(part, seed, count, cutouts.get(key))
            elif role is Role.BODY:
                tasks[key] = self._body(part, seed, count)
            else:
                tasks[key] = self._item(part, seed, count, cutouts.get(key))
        return tasks

    def _cut_from_picture(self, role: Role) -> bool:
        # A body is what is left without the parts, and a living head is drawn uncovered.
        return role is not Role.BODY and not (self.living and role is Role.HEAD)

    def _cut_out(
        self, names: Sequence[str], roles: Sequence[Role], keys: Sequence[str]
    ) -> dict[str, Cutout]:
        # SAM marks every row of the card in one go and cuts out the asked ones, so each part
        # starts from its own pixels. A row SAM misses is left to be drawn from the picture.
        asked = {
            key: plain_name(name)
            for name, role, key in zip(names, roles, keys, strict=True)
            if self._cut_from_picture(role)
        }
        if not asked and (self.living or Role.BODY not in roles):
            return {}
        every = (*self.known, *names)
        rows = list(
            dict.fromkeys(
                plain_name(name) for name in every if self._cut_from_picture(part_role(name))
            )
        )
        if not rows:
            return {}
        found, shell = self.tools.locate(rows)
        marks = {row: mark for row, mark in zip(rows, found, strict=True) if mark is not None}
        if marks:
            self.shell = shell
            self.marks = marks
        asked = {key: part for key, part in asked.items() if part in marks}
        if not asked:
            return {}
        whole = {row for row, mark in marks.items() if not self.living and _split(row, mark)}
        marks = {row: _whole(mark) if row in whole else mark for row, mark in marks.items()}
        cuts = self.tools.cut([_cut(part, marks, part in whole) for part in asked.values()])
        return {key: cut for key, cut in zip(asked, cuts, strict=True) if cut is not None}

    def _draws(  # noqa: PLR0913 - one drawing: picture, prompt, seed, part, second image, size
        self,
        image: Path,
        prompt: str,
        seed: int,
        part: str,
        *,
        second: Path | None = None,
        size: int = PART_SIZE,
        region: Region | None = None,
        lock: Path | None = None,
    ) -> Callable[[int, int, str], Edit]:
        def draw(count: int, round_: int, fixes: str) -> Edit:
            label = f"Drawing the {part}"
            seed_ = seed + 13 * round_
            return Edit(image, prompt + fixes, count, seed_, label, second, size, region, lock)

        return draw

    def _edit_one(  # noqa: PLR0913 - one edit: prompt, seed, part, size, second image, lock
        self,
        prompt: str,
        seed: int,
        part: str,
        size: int = PART_SIZE,
        *,
        second: Path | None = None,
        lock: Path | None = None,
    ) -> Repair:
        def repair(image: Path, number: int) -> Edit:
            label = f"Cleaning the {part}"
            return Edit(image, prompt, 1, seed + number, label, second, size, lock=lock)

        return repair

    def _erasers(
        self,
        names: Sequence[str],
        part: str,
        seed: int,
        size: int = PART_SIZE,
        lock: Path | None = None,
    ) -> dict[str, Repair]:
        # The judge found another row's thing in the drawing: a short edit erases just that,
        # which keeps the rest of a good drawing instead of drawing it all again.
        return {
            ITEM_PROBLEM + name: self._edit_one(
                erase_prompt(name), seed + 60, part, size, lock=lock
            )
            for name in names
        }

    def _item(self, part: str, seed: int, count: int, cutout: Cutout | None) -> Task:
        if cutout is None:
            return self._drawn_item(part, seed, count)
        return self._cut_item(part, seed, count, cutout)

    def _item_repairs(
        self, plan: Plan, part: str, seed: int, lock: Path | None
    ) -> dict[str, Repair]:
        repairs: dict[str, Repair] = {}
        if plan.worn:
            cleanup = cleanup_prompt(self.subject, part)
            repairs[SKIN_PROBLEM] = self._edit_one(cleanup, seed + 50, part, ITEM_SIZE, lock=lock)
            # The long cleanup kept a green ninja's fingers in his open gloves, and "hand" in a
            # short erase took the whole glove; erasing only the fingers kept it (real PC test).
            repairs[FINGERS_PROBLEM] = self._edit_one(
                erase_prompt("fingers"), seed + 55, part, ITEM_SIZE, lock=lock
            )
        return repairs | self._erasers(plan.erase[:_ASKED_ITEMS], part, seed, ITEM_SIZE, lock)

    def _drawn_item(self, part: str, seed: int, count: int) -> Task:
        plan = yield from plan_item(self.reference, self.subject, part, self.seen, self.known)
        repairs = self._item_repairs(plan, part, seed, None)
        prompt = item_prompt(self.subject, part, plan.erase, plan.worn)
        draws = self._draws(self.reference, prompt, seed, part, size=ITEM_SIZE, region=plan.region)
        judge = item_judge(plan, part, compared=True)
        attempt = Attempt(draws, judge, part, repairs, alone=True)
        images = yield from best_of(attempt, count)
        return (yield from one_each(part, images, seed + 70))

    def _rows_beside(self, part: str) -> list[str]:
        # The rows the drawing of a cut-out may show: the ones SAM missed, which may be in its
        # pixels, and the ones that touch it, which the editor may draw into their gaps. It never
        # sees the others, and none showed up in twelve drawings (real PC test).
        near = self.marks[part].small_one.grown(_TOUCHING)
        marks = [(name, self.marks.get(plain_name(name))) for name in self.known]
        return [name for name, mark in marks if mark is None or near.overlap(mark.small_every)]

    def _cut_item(self, part: str, seed: int, count: int, cutout: Cutout) -> Task:
        plan = yield from plan_cut(
            self.reference,
            self.subject,
            part,
            self._rows_beside(part),
            self.marks[part].spot.region,
            hidden=cutout.hidden,
        )
        # Free to draw anywhere, the editor gave a fingerless glove fingers and a boot its pair;
        # drawn only close to its pixels, a fox's tail ended in the straight edges of the room it
        # was given (real PC tests). So only what is worn is held close.
        lock = cutout.lock if plan.worn else cutout.loose
        # A repair of a cut-out is locked like its drawing, so it cannot touch the part itself.
        repairs = self._item_repairs(plan, part, seed, lock)
        prompt = complete_prompt(part, plan.worn, plan.shape)
        draws = self._draws(cutout.image, prompt, seed, part, size=ITEM_SIZE, lock=lock)
        judge = item_judge(plan, part, compared=False)
        # A cut-out is drawn once: its own pixels are locked, so a second drawing could not
        # change what the judge saw in them, and an oni mask the judge took for skin was drawn
        # ten times. What a worn part's gaps are filled with does change with the seed: one
        # drawing closed a knight's armor over its belt, the next left it open (real PC tests).
        broken = frozenset({BROKEN_PROBLEM})
        attempt = Attempt(draws, judge, part, repairs, rounds=2, redrawn=broken)
        images = yield from best_of(attempt, count)
        if not plan.worn:
            images = yield from finished(part, images, seed + 80, product_prompt(part))
        completed = set(images)
        if singular(part) != part:
            # SAM's best copy of a pair can hold both, and a product photo of one ear drew the
            # pair again (real PC tests), so one is kept after it.
            images = yield from one_each(part, images, seed + 70)
        if plan.worn:
            # The part's own pixels still show the pair, so they stay off a drawing of just one.
            owns = [cutout.own if image in completed else None for image in images]
            images = yield from self._mended(part, images, seed + 90, owns)
        return images

    def _mended(
        self, part: str, images: list[Path], seed: int, owns: Sequence[Own | None]
    ) -> Generator[Request, object, list[Path]]:
        # A mend is for what the editor drew: the part's own pixels go back over it. Whether it
        # closes the cuts there changes from one seed to the next, so a drawing that kept them is
        # mended again and the one with the fewest stays.
        mends = [
            Edit(
                image,
                mend_prompt(part),
                1,
                seed + index,
                f"Finishing the {part}",
                size=ITEM_SIZE,
                denoise=MEND_DENOISE,
                own=own,
            )
            for index, (image, own) in enumerate(zip(images, owns, strict=True))
        ]
        drawn = yield mends
        mended = [images[0] for images in drawn]
        torn = [
            index
            for index, (image, own) in enumerate(zip(mended, owns, strict=True))
            if self.tools.slits(image, own) > _TORN_SHARE
        ]
        if not torn:
            return mended
        again = yield [
            replace(mends[index], count=_MORE_MENDS, seed=seed + len(images) + index)
            for index in torn
        ]
        for index, more in zip(torn, again, strict=True):
            cuts = partial(self.tools.slits, own=owns[index])
            mended[index] = min((mended[index], *more), key=cuts)
        return mended

    def _asked_items(self) -> list[str]:
        # The item rows a body or head is checked for, less the anatomy it has anyway.
        return [name for name in self.items if not own_anatomy(name)][:_ASKED_ITEMS]

    def _body(self, part: str, seed: int, count: int) -> Task:
        if self.subject.kind is Kind.OBJECT:
            images = yield from best_of(self._object_body(part, seed), count)
            if self.shell is None:
                return images
            prompt = clean_prompt(part)
            return (yield from finished(part, images, seed + 90, prompt, CLEAN_DENOISE))
        # Every item row comes off, even one the worn list missed or counts as anatomy: an angel
        # kept her wings and a boy his mask otherwise (real PC tests).
        # A person's body is the bald base under everything. A hair row is its own part, so the
        # body loses it even on a creature (a long-haired demon kept hair to its feet otherwise,
        # real PC test).
        person = self.subject.kind is Kind.PERSON
        hair = person or any(part_role(name) is Role.HAIR for name in self.known)
        erase = tuple(
            dict.fromkeys([*self.items, *self.seen, *(["all of its hair"] if hair else [])])
        )
        erase = erase[:MAX_ERASED]
        skin = ""
        if person:
            asked_color = Question(SKIN_COLOR_QUESTION, tokens=_WORD_TOKENS)
            ((said,),) = yield [Ask(self.reference, (asked_color,), False)]
            skin = skin_color(said)
        prompt = body_prompt(self.subject, erase, skin)
        asked = self._asked_items()
        checks, checked = _item_checks(asked)
        questions = [Question(DRESSED_QUESTION), *checks]
        tags = [DRESSED_PROBLEM, *checked]
        repairs = self._erasers(asked, part, seed)
        if hair:
            # The bald edit takes off the hair the editor keeps on the body. The whole picture is
            # asked: hair down to the feet stayed on a body checked only at the top.
            questions.append(Question(HAIR_QUESTION))
            tags.append(HAIR_PROBLEM)
            repairs[HAIR_PROBLEM] = self._edit_one(BALD_PROMPT, seed + 50, part)
        judge = Judge(tuple(questions), tuple(tags))
        draws = self._draws(self.reference, prompt, seed, part)
        return (yield from best_of(Attempt(draws, judge, part, repairs), count))

    def _object_body(self, part: str, seed: int) -> Attempt:
        pieces = [name for name in self.known if part_role(name) is Role.ITEM]
        prompt = body_prompt(self.subject, tuple(name.lower() for name in pieces))
        # With its pieces marked, the body keeps its own pixels and only the places the pieces
        # leave are drawn: drawn whole, a car's body came back as another car. A marked piece
        # is white under the lock already, so only the ones SAM missed are asked about: asked
        # about them all, the judge saw wheels in the empty wheel wells and the body was drawn
        # twelve times (real PC tests).
        asked = [name.lower() for name in pieces if plain_name(name) not in self.marks]
        asked = asked[:_ASKED_ITEMS]
        checks, checked = _item_checks(asked)
        judge = Judge(tuple(checks), tuple(checked)) if asked else None
        # A missed piece is still in the locked pixels, so its eraser works without the lock.
        erasers = self._erasers(asked, part, seed)
        draws = self._draws(self.reference, prompt, seed, part, lock=self.shell)
        rounds = ROUNDS if self.shell is None else 1
        return Attempt(draws, judge, part, erasers, rounds)

    def _head_with_hair(self, seed: int) -> Task:
        # Every item row is asked about too, and erased alone if the head still shows it.
        asked = self._asked_items()
        checks, checked = _item_checks(asked)
        judge = Judge((Question(COVERED_QUESTION), *checks), (COVERED_PROBLEM, *checked))
        prompt = head_prompt(self.subject)
        located = Question(locate_question("head"), tokens=_BOX_TOKENS)
        ((box,),) = yield [Ask(self.reference, (located,), False)]
        region = close_up(box, PART_SIZE, _HEAD_MARGIN)
        fix = self._edit_one(uncover_prompt(self.subject), seed + 50, "head", second=self.reference)
        uncover = {COVERED_PROBLEM: fix, **self._erasers(asked, "head", seed)}
        attempt = Attempt(
            self._draws(self.reference, prompt, seed, "head", region=region), judge, "head", uncover
        )
        return (yield from best_of(attempt, 1))

    def _hair(self, part: str, seed: int, count: int, cutout: Cutout | None) -> Task:
        if cutout is not None:
            draws = self._draws(
                cutout.image, WIG_PROMPT, seed, part, size=ITEM_SIZE, lock=cutout.lock
            )
            # Finished lightly, not as a product photo like a held part: shown on its own, a boy's
            # long hair came back seen from behind (real PC test).
            images = yield from best_of(Attempt(draws, _hair_judge(), part), count)
            prompt = clean_prompt(part)
            return (yield from finished(part, images, seed + 90, prompt, CLEAN_DENOISE))
        # Hair much longer than the head is drawn from a close-up of all of it; drawn from the
        # head it came out cut at the shoulders (real PC test). Shorter hair comes from the head.
        boxes = (Question(locate_question(name), tokens=_BOX_TOKENS) for name in ("hair", "head"))
        ((hair, head),) = yield [Ask(self.reference, tuple(boxes), False)]
        if not reaches_below(hair, head, _LONG_HAIR):
            return (yield from self._from_head(part, HAIR_PROMPT, _hair_judge(), seed, count))
        region = close_up(hair, PART_SIZE, _ITEM_MARGIN)
        prompt = figure_hair_prompt(self.subject)
        draws = self._draws(self.reference, prompt, seed, part, region=region)
        return (yield from best_of(Attempt(draws, _hair_judge(), part), count))

    def _from_head(self, part: str, prompt: str, judge: Judge, seed: int, count: int) -> Task:
        (head,) = yield Wait(HEAD_TASK)
        return (
            yield from best_of(Attempt(self._draws(head, prompt, seed, part), judge, part), count)
        )


def _split(name: str, mark: Found) -> bool:
    # An object's part named as one thing (a blade, not wheels) that SAM finds in pieces is cut
    # whole, from every piece; on a character the same word names separate things, such as a
    # tube top and a band on the arm (real PC tests).
    return singular(name) == name and in_pieces(mark.small_one, mark.small_every)


def _whole(mark: Found) -> Found:
    spot = find_spot(mark.small_every, PART_SIZE) or mark.spot
    return Found(spot, mark.every, mark.every, mark.small_every, mark.small_every)


def _cut(part: str, marks: dict[str, Found], every: bool) -> Cut:
    # A smaller part sits in front of a bigger one (a pouch on a belt, a belt on a dress), so
    # every copy of the smaller ones comes off the cut. Hair is mostly hidden by the head, so
    # its outline says little about its shape and the editor draws freely around it.
    mark = marks[part]
    others = []
    for name, other in marks.items():
        if name == part or other.spot.area >= mark.spot.area:
            continue
        which = in_front(mark.small_one, other.small_one, other.small_every)
        if which is not None:
            others.append(other.every if which == EVERY else other.one)
    hair = part_role(part) is Role.HAIR
    return Cut(part, mark.spot.region, mark.one, tuple(others), hair, every)


def _bald_judge() -> Judge:
    return Judge((Question(HAIR_QUESTION, _TOP),), (HAIR_PROBLEM,))


def _hair_judge() -> Judge:
    questions = tuple(Question(FACE_QUESTION, tile) for tile in TILES)
    return Judge(questions, (SKIN_PROBLEM,) * len(questions))


# The number of batches run so far and what the next one does.
Progress = Callable[[int, str], None]


def run_tasks(tools: Tools, tasks: dict[str, Task], progress: Progress) -> dict[str, list[Path]]:
    # Steps every task to its next request, then runs all waiting requests of one kind together.
    # It keeps to the same kind (and so the same loaded model) while any task still wants it.
    done: dict[str, list[Path]] = {}
    waiting: dict[str, Request] = {}
    for name, task in tasks.items():
        _advance(name, task, None, waiting, done)
    kind: type = Ask
    batches = 0
    while waiting:
        _resolve_waits(tasks, waiting, done)
        ready = {name: request for name, request in waiting.items() if isinstance(request, list)}
        if not ready:
            raise RuntimeError("The parts are waiting on each other.")
        if not any(isinstance(request[0], kind) for request in ready.values()):
            kind = Edit if kind is Ask else Ask
        batch = {name: request for name, request in ready.items() if isinstance(request[0], kind)}
        flat = [item for request in batch.values() for item in request]
        verb = "Drawing" if kind is Edit else "Checking"
        batches += 1
        progress(batches, f"{verb} the {_names(batch)}")
        results = tools.edit(flat) if kind is Edit else tools.ask(flat)
        start = 0
        for name, request in batch.items():
            answer = results[start : start + len(request)]
            start += len(request)
            _advance(name, tasks[name], answer, waiting, done)
    return done


def _resolve_waits(
    tasks: dict[str, Task], waiting: dict[str, Request], done: dict[str, list[Path]]
) -> None:
    for name, request in list(waiting.items()):
        if isinstance(request, Wait) and request.task in done:
            _advance(name, tasks[name], done[request.task], waiting, done)


def _advance(
    name: str,
    task: Task,
    answer: object,
    waiting: dict[str, Request],
    done: dict[str, list[Path]],
) -> None:
    try:
        waiting[name] = task.send(answer)
    except StopIteration as stop:
        waiting.pop(name, None)
        done[name] = stop.value


def _names(batch: dict[str, Request]) -> str:
    names = [name.rpartition("#")[0] for name in batch if name != HEAD_TASK] or ["head"]
    return ", ".join(dict.fromkeys(names))
