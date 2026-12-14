import pytest

from wf_create.core.part_prompts import (
    MAX_SUGGESTED,
    SUGGEST_PROMPT,
    Kind,
    Role,
    Subject,
    guess_subject,
    parse_suggestion,
    part_prompt,
    part_role,
    plain_name,
    uses_base_body,
)

WITCH = Subject("witch", Kind.PERSON)
WOLF = Subject("wolf", Kind.CREATURE)
CAR = Subject("car", Kind.OBJECT)


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("Body", Role.BODY),
        (" base  body ", Role.BODY),
        ("Main body", Role.BODY),
        ("Corpo", Role.BODY),
        ("Head", Role.HEAD),
        ("cabeça", Role.HEAD),
        ("Hair", Role.HAIR),
        ("Body armor", Role.ITEM),
    ],
)
def test_part_role_reads_the_name(name, role):
    assert part_role(name) == role


@pytest.mark.parametrize(
    ("name", "plain"),
    [("Green dress", "dress"), ("dark  Grey boots", "boots"), ("Wheel", "Wheel"), ("Red", "Red")],
)
def test_plain_name_drops_colour_words(name, plain):
    assert plain_name(name) == plain


def test_a_worn_item_prompt_names_the_subject_and_leaves_out_the_other_parts():
    prompt = part_prompt("Green dress", WITCH, ("Body", "Head", "Hair", "Green dress", "Hat"))

    assert prompt.startswith("Image 1 shows a witch. Draw only its dress")
    assert "Green" not in prompt
    assert "as if the witch became invisible" in prompt
    assert "never lower the sleeves" in prompt
    assert "Nothing is inside it" in prompt
    assert "none of its other pieces (Hair, Hat)" in prompt
    assert "Pure white background" in prompt


def test_the_same_item_template_serves_any_subject():
    witch = part_prompt("Hat", WITCH)
    wolf = part_prompt("Hat", WOLF)

    assert witch.replace("witch", "wolf") == wolf


def test_an_object_piece_is_taken_apart_from_the_object():
    prompt = part_prompt("Wheel", CAR, ("Main body", "Wheel", "Windows"))

    assert prompt.startswith(
        "Image 1 shows a car. Take it apart and keep only its Wheel: remove the Windows and "
        "everything else"
    )
    assert "If there are several of them, draw only one" in prompt


def test_an_object_body_is_the_object_without_its_pieces():
    prompt = part_prompt("Main body", CAR, ("Main body", "Wheels", "Windows"))

    assert prompt.startswith("Image 1 shows a car. Take it apart: remove its Wheels, Windows")
    assert "None of the removed parts may appear anywhere" in prompt
    assert "empty opening" in prompt


def test_a_person_body_is_bare_and_shaped_like_the_mannequin():
    prompt = part_prompt("Body", WITCH, ("Body", "Hat"))

    assert "mannequin in image 2" in prompt
    assert "remove all clothes" in prompt
    assert "completely bald" in prompt
    assert "same body shape, proportions, pose" in prompt


def test_a_creature_body_keeps_its_own_skin_and_needs_no_mannequin():
    prompt = part_prompt("Body", WOLF, ("Body", "Saddle"))

    assert "image 2" not in prompt
    assert "fur or scales" in prompt
    assert "(Saddle)" in prompt


def test_head_and_hair_prompts():
    assert "completely bald" in part_prompt("Head", WITCH)
    assert "empty wig" in part_prompt("Hair", WITCH)


def test_only_a_person_body_uses_the_base_body():
    assert uses_base_body("Body", WITCH)
    assert not uses_base_body("Body", WOLF)
    assert not uses_base_body("Main body", CAR)
    assert not uses_base_body("Hat", WITCH)


@pytest.mark.parametrize(
    ("names", "kind"),
    [(("Hat", "Hair"), Kind.PERSON), (("Wheel", "Glass"), Kind.OBJECT), ((), Kind.OBJECT)],
)
def test_guess_subject_from_hand_typed_rows(names, kind):
    assert guess_subject(names).kind is kind


def test_suggest_prompt_asks_for_the_subject_first():
    assert SUGGEST_PROMPT.startswith("First line: what the main subject is")


def test_a_person_suggestion_starts_with_body_head_and_hair():
    suggestion = parse_suggestion("young witch | PERSON\nHat\nhead\nGreen dress\nHair\nBoots\n")

    assert suggestion.subject == Subject("young witch", Kind.PERSON)
    assert suggestion.names == ("Body", "Head", "Hair", "Hat", "Dress", "Boots")


def test_a_creature_suggestion_starts_with_the_body():
    suggestion = parse_suggestion("Wolf | creature\nSaddle")

    assert suggestion.subject == Subject("wolf", Kind.CREATURE)
    assert suggestion.names == ("Body", "Saddle")


def test_an_object_suggestion_starts_with_one_main_body():
    suggestion = parse_suggestion("red sports car | OBJECT\nBody\nwheels\nGlass")

    assert suggestion.subject == Subject("sports car", Kind.OBJECT)
    assert suggestion.names == ("Main body", "Wheels", "Glass")


def test_a_kind_alone_gets_a_generic_subject_name():
    assert parse_suggestion("OBJECT\nhandle").subject == Subject("object", Kind.OBJECT)


def test_a_suggestion_without_a_subject_line_keeps_only_items():
    suggestion = parse_suggestion("1. Hat\n- Cloak\n\n* hat\nBoots.\nhead\n")

    assert suggestion.subject is None
    assert suggestion.names == ("Hat", "Cloak", "Boots")


def test_a_suggestion_caps_the_list_and_drops_long_lines():
    lines = [f"part {index}" for index in range(20)] + ["x" * 80]

    names = parse_suggestion("\n".join(lines)).names

    assert len(names) == MAX_SUGGESTED
    assert all(len(name) < 40 for name in names)


def test_a_suggestion_of_nothing_is_empty():
    assert parse_suggestion(None).names == ()
    assert parse_suggestion("").subject is None


def test_item_prompts_use_the_right_article():
    assert part_prompt("Handle", Subject("old lantern", Kind.OBJECT)).startswith(
        "Image 1 shows an old lantern."
    )


def test_no_prompt_names_the_back_view():
    prompts = [
        part_prompt(name, subject, ("Body", "Hat", "Wheel"))
        for name in ("Body", "Head", "Hat", "Wheel", "Main body")
        for subject in (WITCH, WOLF, CAR)
    ]

    assert not any("its back" in prompt for prompt in prompts)


def test_characters_face_front_and_objects_keep_their_view():
    assert "same front view" in part_prompt("Body", WITCH, ("Body", "Hat"))
    assert "same front view" in part_prompt("Hat", WOLF, ("Body", "Hat"))
    assert "same view and camera angle" in part_prompt("Wheel", CAR, ("Main body", "Wheel"))


def test_a_suggestion_drops_anatomy_and_surface_details():
    owl = parse_suggestion("owl | CREATURE\nWings\nFeet\nBeak\nTail\nSaddle\nArm ribbon")
    axe = parse_suggestion("axe | OBJECT\nBlade\nCarved runes\nHandle\nMetal bands")

    assert owl.names == ("Body", "Saddle", "Arm ribbon")
    assert axe.names == ("Main body", "Blade", "Handle", "Metal bands")


def test_a_creature_keeps_its_hair_when_suggested():
    demon = parse_suggestion("demon | CREATURE\nMask\nLong hair\nHorns")

    assert demon.names == ("Body", "Mask", "Long hair")


@pytest.mark.parametrize("text", ["owl | CREATURE\nWings\nBeak", "vase | OBJECT", "cat | CREATURE"])
def test_a_creature_or_object_with_nothing_to_take_off_gets_no_rows(text):
    assert parse_suggestion(text).names == ()


def test_a_person_with_nothing_to_take_off_still_gets_body_head_and_hair():
    assert parse_suggestion("mannequin | PERSON").names == ("Body", "Head", "Hair")
