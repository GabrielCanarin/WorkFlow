# Run by a second Blender in the background, so that the user's own never freezes. It stays open and
# reads which steps of a retopology to do: the step, the number of quads and the files.
import importlib
import json
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

ADDON = Path(__file__).resolve().parent


def _steps() -> Mapping[str, Callable[..., None]]:
    # The add-on is a package inside a folder this Blender knows nothing about.
    if str(ADDON.parent) not in sys.path:
        sys.path.append(str(ADDON.parent))
    return importlib.import_module(f"{ADDON.name}.services.retopology_steps").STEPS


def serve(requests: Iterable[str]) -> None:
    # A step a line, until nobody is left to ask. The answer is a file: nothing in it when all went
    # well, or what to tell the user.
    steps = _steps()
    for request in requests:
        asked = json.loads(request)
        step, dense_quads, *files = asked["arguments"]
        refusal = ""
        try:
            steps[step](int(dense_quads), *files)
        except Exception as error:
            if type(error) is ValueError:
                # Said to the user. Its kinds, like that of a system without an answer, are not.
                refusal = str(error)
            else:
                # This Blender goes on with the next step. The log keeps where it broke.
                traceback.print_exc()
                refusal = f"The step {step} broke: {type(error).__name__}: {error}"
        answer = Path(asked["answer"])
        unfinished = answer.with_suffix(".part")
        unfinished.write_text(refusal, encoding="utf-8")
        unfinished.replace(answer)


if __name__ == "__main__":
    serve(sys.stdin)
