import pytest

from wf_create.core.part_prompts import (
    COLOR_PROBLEM,
    ITEM_PROBLEM,
    MAX_SUGGESTED,
    SUGGEST_PROMPT,
    WIG_PROMPT,
    Kind,
    Role,
    Subject,
    body_prompt,
    clean_prompt,
    cleanup_prompt,
    complete_prompt,
    distinct,
    fix_sentence,
    head_prompt,
    item_prompt,
    mend_prompt,
    own_anatomy,
    parse_subject,
    parse_suggestion,
    part_role,
    plain_name,
    product_prompt,
    shape_question,
    shape_word,
    shown_question,
    singular,
    skin_color,
    worn_question,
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
    [
        ("Green dress", "dress"),
        ("dark  Grey boots", "boots"),
        ("Wheel", "Wheel"),
        ("Red", "Red"),
        ("Tail light", "Tail light"),
        ("Red brake light", "brake light"),
    ],
)
def test_plain_name_drops_colour_words(name, plain):
    assert plain_name(name) == plain


@pytest.mark.parametrize(
    ("names", "kept"),
    [
        (["crop top", "denim shorts", "top", "shorts"], ["top", "shorts"]),
        (["necklace", "gold thin necklace"], ["necklace"]),
        (["wing", "wings"], ["wing"]),
        (["belt", "belt pouch"], ["belt", "belt pouch"]),
        (["left glove", "right glove"], ["left glove", "right glove"]),
        (["hat", "hat"], ["hat"]),
    ],
)
def test_distinct_keeps_the_shorter_name_of_each_thing(names, kept):
    assert distinct(names) == kept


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


@pytest.mark.parametrize(
    ("line", "subject"),
    [
        ("young witch | PERSON", Subject("young witch", Kind.PERSON)),
        ("- red fox | creature.", Subject("fox", Kind.CREATURE)),
        ("OBJECT", Subject("object", Kind.OBJECT)),
        ("a witch", None),
    ],
)
def test_parse_subject_reads_the_name_and_kind(line, subject):
    assert parse_subject(line) == subject


def test_an_item_prompt_keeps_the_part_in_place_and_erases_the_rest():
    prompt = item_prompt(WITCH, "dress", ("hat", "boots"), worn=False)

    assert prompt.startswith("Erase the witch from image 1 and keep ONLY the dress")
    assert "Erase the body and the hat, boots." in prompt
    assert "copy it exactly as it looks in image 1" in prompt
    assert "lining" not in prompt


def test_a_worn_item_prompt_asks_for_the_lining_and_no_skin():
    prompt = item_prompt(WITCH, "dress", (), worn=True)

    assert "Erase the body and the everything else." in prompt
    assert "dark inside lining of the dress" in prompt
    assert "no skin anywhere" in prompt


def test_an_object_piece_is_taken_apart():
    prompt = item_prompt(Subject("old lantern", Kind.OBJECT), "handle", ("glass",), worn=True)

    assert prompt.startswith("Image 1 shows an old lantern. Take it apart and keep only its handle")
    assert "remove the glass and everything else" in prompt
    assert "lining" not in prompt


@pytest.mark.parametrize(
    ("answer", "color"),
    [
        ("Green.", "green"),
        (" Light green\n", "light green"),
        ("fair", ""),
        ("Pale pink", ""),
        ("light brown", ""),
        ("The skin is pale green in color", ""),
        ("None", ""),
        ("not visible", ""),
        ("#7fb069", ""),
        ("", ""),
    ],
)
def test_skin_color_keeps_only_a_plain_color_no_person_is_born_with(answer, color):
    assert skin_color(answer) == color


def test_a_person_body_names_the_skin_color_it_is_given():
    # "The same color as the skin that shows" alone left a green ninja pink in every drawing; with
    # the color named it came back green (real PC test).
    told = body_prompt(WITCH, (), "green")

    assert "smooth simple green skin, the same color as the skin that shows in image 1" in told
    assert "smooth simple skin in the same color as the skin that shows" in body_prompt(WITCH, ())
    assert "green" not in body_prompt(WOLF, (), "green")


def test_body_prompts_follow_the_kind():
    assert "like a toy figure with no anatomical details" in body_prompt(WITCH, ("hat",))
    assert "wears, carries or holds (hat)." in body_prompt(WITCH, ("hat",))
    assert "skin, fur or scales" in body_prompt(WOLF, ())
    assert "toy figure" not in body_prompt(WOLF, ())
    assert "remove its wheels, glass completely" in body_prompt(CAR, ("wheels", "glass"))


def test_a_cut_out_prompt_completes_one_part_and_changes_nothing_drawn():
    prompt = complete_prompt("Gloves", worn=False)

    assert prompt.startswith("Image 1 shows a glove cut out of a picture, with gaps")
    assert "Complete it into one whole glove" in prompt
    assert "Change nothing that is already drawn and add nothing else." in prompt
    assert "lining" not in prompt


def test_a_mostly_hidden_cut_out_is_told_its_shape():
    # Left to guess, the editor drew a round shield behind a knight as a teardrop (real PC test).
    prompt = complete_prompt("Shield", worn=False, shape="round")

    assert "add nothing else. The whole shield is round." in prompt
    assert "The whole" not in complete_prompt("Shield", worn=False)


@pytest.mark.parametrize(
    ("answer", "shape"),
    [("Round.", "round"), ("heart shaped", "heart shaped"), ("It is a circle", ""), ("None", "")],
)
def test_shape_word_keeps_one_or_two_plain_words(answer, shape):
    assert shape_word(answer) == shape


@pytest.mark.parametrize(
    ("name", "own"), [("Ears", True), ("Fox ears", True), ("Wings", False), ("Tail", False)]
)
def test_own_anatomy_is_a_body_part_every_body_has(name, own):
    assert own_anatomy(name) is own


def test_the_shown_question_names_the_part():
    asked = shown_question("Gold ring")

    assert asked == "Does this picture show a gold ring? Answer only YES or NO."


def test_the_shape_question_names_the_part_and_the_subject():
    asked = shape_question(WITCH, "Shield")

    assert asked == "What shape is the shield of this witch? Answer in one or two words."


def test_a_worn_cut_out_prompt_asks_for_the_lining_and_no_skin():
    prompt = complete_prompt("Hood", worn=True)

    assert "openings, where the body went in, show the dark inside lining" in prompt
    assert "no skin anywhere" in prompt


def test_a_worn_cut_out_continues_its_own_material_where_something_crossed_it():
    # Told only of the lining, the editor painted it where a belt crossed an armor and where the
    # legs crossed a dress (real PC tests).
    prompt = complete_prompt("Torso armor", worn=True)

    assert "Where something crossed in front of it, continue the torso armor in its own " in prompt
    assert "crossed" not in complete_prompt("Torso armor", worn=False)


def test_the_worn_question_counts_a_weapon_or_bag_strapped_on_as_not_worn():
    # Asked whether it was worn rather than held or carried, the vision model said yes for a
    # knife in a sheath on a ninja's leg (real PC test).
    asked = worn_question("Combat knife")

    assert asked.startswith(
        "Is the Combat knife clothing, armor, shoes or jewelry worn on the body"
    )
    assert "tool, weapon, bag or other object that is held, carried or strapped on" in asked


def test_the_product_prompt_shows_one_part_on_its_own_facing_the_camera():
    prompt = product_prompt("Wheels")

    assert prompt.startswith("Show the wheel from image 1 on its own as a product photo")
    assert "whole, centered and facing the camera" in prompt
    assert "Keep its colors, materials and details." in prompt
    assert prompt.endswith("no text.")


def test_the_clean_prompt_keeps_the_part_as_it_is_and_smooths_its_edges():
    prompt = clean_prompt("Gloves")

    assert prompt.startswith("Clean up image 1: keep the same glove with the same shape")
    assert "colors, materials and details" in prompt
    assert "with no specks, seams or jagged steps" in prompt
    # Told to remove what is not part of it, the editor took a knight's crest off his tabard.
    assert "not part of it" not in prompt
    assert prompt.endswith("no text.")


def test_the_mend_prompt_asks_for_the_same_part_without_its_tears_and_threads():
    prompt = mend_prompt("Gloves")

    assert prompt.startswith("Mend image 1: show the same glove whole and like new")
    assert "same shape, pose, colors, materials and details" in prompt
    assert "Close every tear, hole and slit with its own material" in prompt
    assert "loose thread" in prompt
    assert prompt.endswith("no text.")


def test_cut_out_hair_is_completed_as_an_empty_wig():
    assert WIG_PROMPT.startswith("Image 1 shows a hair cut out of a picture")
    assert "like an empty wig" in WIG_PROMPT
    assert "no face and no skin" in WIG_PROMPT


def test_no_prompt_names_the_back_view():
    prompts = [
        item_prompt(WITCH, "dress", ("hat",), worn=True),
        body_prompt(WITCH, ()),
        body_prompt(WOLF, ()),
        body_prompt(CAR, ()),
        head_prompt(WITCH),
        cleanup_prompt(WITCH, "dress"),
        complete_prompt("dress", worn=True),
        WIG_PROMPT,
    ]

    assert not any("back view" in prompt or "its back" in prompt for prompt in prompts)
    assert all(prompt.endswith("no text.") for prompt in prompts)


def test_each_problem_has_one_fix_sentence():
    assert fix_sentence(COLOR_PROBLEM, "dress") == (
        " The dress keeps exactly the same colors as in image 1."
    )
    assert "The belt must be erased" in fix_sentence(ITEM_PROBLEM + "belt", "dress")
    # Skin and hair are fixed by editing the drawing, not by a sentence.
    assert fix_sentence("skin", "dress") == ""


@pytest.mark.parametrize(
    ("name", "one"),
    [
        ("Boots", "Boot"),
        ("foxy ears", "foxy ear"),
        ("Wings", "Wing"),
        ("Accessories", "Accessory"),
        ("Pouches", "Pouch"),
        ("Brushes", "Brush"),
        ("Boxes", "Box"),
        ("Dress", "Dress"),
        ("Shorts", "Shorts"),
        ("Glasses", "Glasses"),
        ("Sword", "Sword"),
        ("Cactus", "Cactus"),
    ],
)
def test_singular_names_one_of_a_pair_but_not_a_one_piece_item(name, one):
    assert singular(name) == one
