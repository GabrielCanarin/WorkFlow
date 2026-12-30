from wf_create.reflow.notes import Notes
from wf_create.runtime.path_run import Stage


def test_notes_tell_every_stage_as_it_begins():
    told = []
    notes = Notes(told.append)

    notes.begin(Stage.CLEAN)
    notes.begin(Stage.QUADS)

    assert told == [Stage.CLEAN, Stage.QUADS]
    assert [line.split(" s: ")[1] for line in notes.text.splitlines()] == ["clean", "quads"]


def test_notes_without_a_step_that_breaks_keep_its_reason(capsys):
    notes = Notes(lambda _: None)

    with notes.without("limbs"):
        raise IndexError("no such limb")
    with notes.without("rings"):
        pass

    assert notes.text.endswith("without limbs: IndexError: no such limb")
    assert "no such limb" in capsys.readouterr().err
