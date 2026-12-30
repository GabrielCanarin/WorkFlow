# A mesh whose two sides are nearly alike: both are made, the better one is
# reflected, and the parts that differ get quads of their own.
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy

from ..core.quads import TriangleMesh
from .corner_run import CORNERS, FOLLOWED, PLAIN, CornerRun
from .programs import GeometryWorker, ProgramError
from .retopology_part import RIMS, PartRun, save_mesh

_FOLDERS = {1: "above", -1: "below"}
# The guides of a side, on the turned mesh.
_GUIDES = "guides.npz"
# How many quads a part is laid out for, beside the room it takes. Its border fixes most of them,
# and some layouts fit it better than others. Two are tried at once.
_TRIES = ((1.0, 1.2), (1.4, 0.75), (1.8, 0.6))
# So few flaws that no other layout is tried: those of any closed shape, and a share of the quads.
_ANYWHERE, _GOOD = 8, 0.03
_FEWEST = 16
# How many layouts are made at the same time, where there are so many processors.
_MOST_FILLED = 12
# A part a row off turns the loops that go through it into a helix: so many quads of one are as bad
# as an irregular vertex.
_WINDING = 0.25
# How many triangles of its surface go under each quad of a part.
_FACES, _FEWEST_FACES = 12, 3_000

# What to tell the user about.
Enter = Callable[[str], None]


@dataclass(frozen=True)
class Twin:
    # The mirror across X, once the mesh is turned so many degrees around Z.
    turn: float
    place: float
    # The vertices without a counterpart on the other side.
    apart: numpy.ndarray
    # The side that was made, once it is known, or the one that has to be.
    side: int | None = None


@dataclass(frozen=True)
class Asked:
    # The dense quads of the whole mesh, those of one side, and how many of these stay: 0 for as
    # many as the shape needs. Then how much they change size and the relief that counts.
    dense: int
    side: int
    final: int
    sizes: tuple[str, ...]
    # The file with the guides once it is there, or nothing without any.
    guides: Callable[[], str]


@dataclass(frozen=True)
class Filling:
    # The quads of a part, sewn into their opening, and what is wrong with them.
    flaws: int
    # The quads of the whole mesh whose row runs beside itself with this part in it, a helix twice.
    winding: float
    file: str

    @property
    def disorder(self) -> float:
        return self.flaws + _WINDING * self.winding


def _good(filling: Filling, room: float) -> bool:
    # Not by its winding: the rows of the whole mesh count there, and later steps cut a helix.
    return filling.flaws <= _ANYWHERE + _GOOD * room


def _silent(_message: str) -> None:
    pass


def found_twin(run: PartRun, dense: int, final: int, *heat: str) -> Twin | None:
    # A map of the detail the user made has to be alike on both sides too.
    run.step("compare", dense, str(final), "clean.npz", "twin.npz", *heat)
    return saved_twin(run)


def saved_twin(run: PartRun) -> Twin | None:
    with numpy.load(run.path("twin.npz")) as found:
        if not found["alike"]:
            return None
        side = int(found["side"]) if "side" in found else None
        return Twin(float(found["turn"]), float(found["place"]), found["apart"], side)


def save_twin(run: PartRun, twin: Twin) -> None:
    numpy.savez(run.path("twin.npz"), turn=twin.turn, place=twin.place, apart=twin.apart)


class TwinRun:
    # The files of the whole mesh are in the folder of `run`. The other worker does what can be done
    # at the same time.
    def __init__(
        self,
        run: PartRun,
        other: GeometryWorker,
        asked: Asked,
        enter: Enter,
        corners: CornerRun,
    ) -> None:
        self._run, self._asked, self._enter = run, asked, enter
        self._corners = corners
        self._failed = threading.Event()
        self._second = replace(run, worker=other, cancelled=self._unwanted)

    def made(
        self, twin: Twin, rebuilt: TriangleMesh | None, heat: Future[None] | None
    ) -> tuple[Twin, TriangleMesh]:
        # One side and its reflection, in a folder of their own.
        if twin.side is not None:
            self._corners.on_side(self._run.inside(_FOLDERS[twin.side]), twin.side)
            _, made = self._reflected(twin.side, self._run, rebuilt, heat)
            return twin, made
        for side, folder in _FOLDERS.items():
            self._corners.on_side(self._run.inside(folder), side)
        with ThreadPoolExecutor(1) as beside:
            try:
                return self._calmer_side(twin, heat, beside)
            except BaseException:
                self._failed.set()
                raise

    def held(self, name: int) -> str:
        # Both sides, in a file of the whole mesh.
        side, corners = self._run.inside(_FOLDERS[name]), self._corners
        following = corners.follow(side, self._asked.side)

        def lay(share: float, output: str) -> None:
            if share < 1:
                self._fit(side, share, output)
            self._sewn(side, name, "clean.npz", output)

        def follow() -> None:
            following.result()
            if side.path(FOLLOWED).is_file():
                self._sewn(side, name, CORNERS, FOLLOWED)

        return corners.held(lay, follow, following, corners.share_of(side))

    def _unwanted(self) -> bool:
        return self._failed.is_set() or self._run.cancelled()

    def _calmer_side(
        self, twin: Twin, heat: Future[None] | None, beside: ThreadPoolExecutor
    ) -> tuple[Twin, TriangleMesh]:
        # The one with the fewest flaws once it is made, or the only one the engine can make.
        waiting = beside.submit(self._tried, -1, self._second, heat)
        above = self._tried(1, self._run, heat)
        sides = [each for each in (above, waiting.result()) if each is not None]
        if not sides:
            raise ProgramError("The engine could not make either side.")
        _, side, rebuilt = min(sides, key=lambda each: each[0])
        return replace(twin, side=side), rebuilt

    def _tried(
        self, side: int, whole: PartRun, heat: Future[None] | None
    ) -> tuple[float, int, TriangleMesh] | None:
        try:
            flaws, rebuilt = self._reflected(side, whole, None, heat)
        except ProgramError:
            return None
        return flaws, side, rebuilt

    def _reflected(
        self,
        side: int,
        whole: PartRun,
        rebuilt: TriangleMesh | None,
        heat: Future[None] | None,
    ) -> tuple[float, TriangleMesh]:
        # The quads of that side and their reflection: how many flaws they have, and the surface
        # they were laid out on.
        run = whole.inside(_FOLDERS[side])
        # Only one of the two moves the bar.
        enter = self._enter if whole is self._run else _silent
        enter("Preparing the surface")
        given = map(whole.file, ("surface.npz", "clean.npz", "twin.npz"))
        run.step("even", 0, str(side), *given, run.file("clean.npz"), run.file("surface.npz"))
        if rebuilt is None:
            rebuilt = run.rebuilt(self._asked.dense, self._asked.side)
        else:
            run.find_rims()
        save_mesh(run.path("rebuilt.npz"), rebuilt)
        if heat is not None:
            heat.result()
        enter("Designing the flow")
        self._design(whole, run)
        layout = run.layout()
        enter("Tracing the flow")
        traced = run.traced(layout)
        enter("Placing the quads")
        run.place_calmest(traced, self._asked.side, run.file("surface.npz"), PLAIN)
        enter("Laying the quads on the surface")
        files = (*map(whole.file, ("clean.npz", "twin.npz")), *map(run.file, (PLAIN, "flaws.npy")))
        run.step("count_flaws", 0, str(side), *files)
        return float(numpy.load(run.path("flaws.npy"))), rebuilt

    def _design(self, whole: PartRun, run: PartRun) -> None:
        files = [run.file(name) for name in ("surface.npz", RIMS, "rebuilt.npz")]
        files += [self._turned_guides(whole, run), run.file("flow.npz")]
        if self._asked.sizes:
            turned = run.file("heat.npz")
            run.step("turn_heat", 0, *map(whole.file, ("heat.npz", "twin.npz")), turned)
            files += [turned, *self._asked.sizes]
        with numpy.load(run.path("clean.npz")) as clean:
            # The rest of the quads go where the sides differ.
            final = round(self._asked.final * float(clean["share"]))
        run.step("design", self._asked.side, str(final), *files)

    def _turned_guides(self, whole: PartRun, run: PartRun) -> str:
        given = self._asked.guides()
        if not given:
            return ""
        turned = run.file(_GUIDES)
        run.step("turn_guides", 0, given, whole.file("twin.npz"), turned)
        return turned

    def _fit(self, side: PartRun, share: float, output: str) -> None:
        files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz", output)
        side.step("fit", self._asked.side, *map(side.file, files), str(share))

    def _sewn(self, side: PartRun, name: int, shape: str, quads: str) -> None:
        # From those quads of the side, laid on that shape of it, to the same file of the whole.
        files = [*map(self._run.file, ("clean.npz", "twin.npz"))]
        guides = side.file(_GUIDES) if self._asked.guides() else ""
        files += [*map(side.file, (shape, quads)), guides]
        files += [self._run.file("divided.npz")]
        self._run.step("divide", 0, str(name), *files)
        with numpy.load(self._run.path("divided.npz")) as divided:
            parts = range(int(divided["parts"]))
            room = [float(divided[f"room{part}"]) for part in parts]
            lost = [float(divided[f"lost{part}"]) for part in parts]
            loose = [not len(divided[f"ends{part}"]) for part in parts]
        names = ("surface.npz", "clean.npz", "twin.npz", "divided.npz", quads)
        # Without a piece of its own a whole object of the mesh would be gone.
        asked = {part: room[part] for part in parts if loose[part] or lost[part] > _ANYWHERE}
        fillings = [
            best.file
            for part, best in sorted(self._best(asked).items())
            if loose[part] or best.flaws < lost[part]
        ]
        self._run.step("sew", 0, *map(self._run.file, names), *fillings)

    def _best(self, rooms: dict[int, float]) -> dict[int, Filling]:
        # The layout with the least disorder for each part among those with few flaws, or the one
        # with the fewest. None for a part the engine finds no way to fill.
        tries, asked = {}, []
        for turn, shares in enumerate(_TRIES):
            for part, room in rooms.items():
                sizes = {max(_FEWEST, round(share * room)) for share in shares}
                # The smallest parts ask for the same number again.
                new = sorted(
                    sizes - {size for before in range(turn) for size in tries[before, part]}
                )
                tries[turn, part] = new
                asked += [(turn, part, quads) for quads in new]
        made = self._all_filled(asked, rooms)
        best = {}
        for part, room in rooms.items():
            found: list[Filling] = []
            for turn in range(len(_TRIES)):
                found += filter(None, (made.get((part, quads)) for quads in tries[turn, part]))
                # A helix is only worth something between those: next to a hole it is nothing.
                fit = [filling for filling in found if _good(filling, room)]
                if fit:
                    best[part] = min(fit, key=lambda filling: filling.disorder)
                    break
            else:
                if found:
                    best[part] = min(found, key=lambda filling: filling.flaws)
        return best

    def _all_filled(
        self, asked: list[tuple[int, int, int]], rooms: dict[int, float]
    ) -> dict[tuple[int, int], Filling | None]:
        # As many at once as there are processors: most of the time they wait for the engine, and
        # share the workers. Those of a later turn are left out once an earlier one of the same part
        # is good.
        good: dict[int, int] = {}
        made: dict[tuple[int, int], Filling | None] = {}

        def fill(each: tuple[int, int, int]) -> None:
            turn, part, quads = each
            if good.get(part, turn) < turn:
                return
            filling = made[part, quads] = self._filled(run, part, quads)
            if filling and _good(filling, rooms[part]):
                good[part] = min(turn, good.get(part, turn))

        run = replace(self._second, worker=self._second.idle)
        with ThreadPoolExecutor(min(os.cpu_count() or 1, _MOST_FILLED)) as beside:
            # The largest take the longest.
            for _ in beside.map(fill, sorted(asked, key=lambda each: (each[0], -each[2]))):
                pass
        return made

    def _filled(self, whole: PartRun, part: int, quads: int) -> Filling | None:
        run, divided = whole.inside(f"part{part}_{quads}"), whole.file("divided.npz")
        try:
            run.step("open_part", 0, str(part), divided, run.file("part.npz"))
            run.even_out("part.npz", max(_FEWEST_FACES, _FACES * quads))
            run.step("design_part", quads, run.file("part.npz"), divided, run.file("flow.npz"))
            traced = run.traced(run.layout())
            save_mesh(run.path("traced.npz"), traced, corners=numpy.array(run.corners(traced)))
            files = [run.file(name) for name in ("flow.npz", "traced.npz", "border.npy")]
            run.step("place_border", quads, str(part), divided, *files)
            border = numpy.load(run.path("border.npy"))
            # A piece of its own has no opening to fit.
            run.place(traced, quads, border if border.any() else None)
            arguments = (str(part), divided, run.file("flow.npz"), run.file("quads.npz"))
            files = map(whole.file, ("clean.npz", "twin.npz"))
            run.step("fill_part", quads, *files, *arguments, run.file("sewn.npz"))
        except ProgramError:
            return None
        with numpy.load(run.path("sewn.npz")) as sewn:
            return Filling(int(sewn["flaws"]), float(sewn["winding"]), run.file("sewn.npz"))
