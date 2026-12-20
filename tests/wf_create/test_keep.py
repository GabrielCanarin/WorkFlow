from pathlib import Path

from wf_create.core.keep import (
    DAY_SECONDS,
    MAX_AGE_DAYS,
    expired,
    held_entries,
    kept_name,
    made_textures,
)


def test_a_file_older_than_seven_days_has_expired():
    now = 1_000_000_000.0

    assert expired(now - MAX_AGE_DAYS * DAY_SECONDS - 1, now)
    assert not expired(now - MAX_AGE_DAYS * DAY_SECONDS + 60, now)


def test_a_kept_copy_never_takes_the_name_of_another_file():
    assert kept_name("Dress", ".png", set()) == "Dress.png"
    assert kept_name("Dress", ".png", {"dress.png"}) == "Dress_2.png"
    assert kept_name("Dress", ".png", {"Dress.png", "Dress_2.png"}) == "Dress_3.png"


def test_a_kept_copy_has_a_path_safe_name():
    assert kept_name('Hat: "big"', ".png", set()).endswith(".png")
    assert ":" not in kept_name('Hat: "big"', ".png", set())


def test_only_a_folder_of_add_on_textures_counts_as_made_by_it():
    assert made_textures("Shark", ["T_Shark_BaseColor.png", "T_Shark_AO.png"])
    assert not made_textures("Shark", ["T_Shark_BaseColor.png", "notes.txt"])
    assert not made_textures("Shark", [])


def test_a_held_file_keeps_the_whole_entry_it_sits_in_under_a_temporary_folder():
    output, pasted = Path("/engine/output"), Path("/pasted")
    held = [
        Path("/engine/output/run1/cut/hat.png"),
        Path("/engine/output/run1/body.png"),
        Path("/pasted/fox.png"),
        Path("/project/references/Hat.png"),
        Path("/engine/output"),
    ]

    entries = held_entries(held, [output, pasted])

    assert entries == {output / "run1", pasted / "fox.png"}
