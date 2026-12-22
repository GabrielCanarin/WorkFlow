# A stand-in for the engine behind the Parts card: it draws numbered files, answers questions by
# rule and finds the parts it is told to.
from collections.abc import Sequence
from pathlib import Path

from wf_create.core.cutout import Spot
from wf_create.core.masks import Mask
from wf_create.runtime.part_work import Ask, Cut, Cutout, Edit, Found, Own, run_tasks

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


def run_one(tools: FakeTools, task):
    return run_tasks(tools, {"x#0": task}, lambda finished, message: None)["x#0"]
