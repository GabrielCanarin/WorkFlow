# Pillar 4: Declared configuration

## Problem

A magic number in the middle of the code (default height, merge tolerance, texture resolution) is invisible to the user, is not saved in the file and changes differently in each place.

## Rule

Everything the user might want to tweak is a declared property of the card it belongs to, with name, description, default, limits and unit. Fixed options are an `Enum` in `core/`, and the property is generated from it.

## How to apply

- New configuration value: first the property on the card, then the test that uses it, then the code.
- A tweak for a single execution (shown in Redo) is an operator property; what the user sets and keeps belongs to the card.
- A per-user preference (valid for every file) goes in `AddonPreferences`.

## Example in the repository

`WF_CreateNodeMesh` in `addons/wf_create/canvas/cards.py` declares `refine`, `final_faces` and `target_height` (length unit). The test `test_generate_scales_to_the_3d_card_height_on_the_ground_at_the_cursor` proves the operator honors the height.

## Common mistakes

- `default=2.0` repeated in the operator and in the property.
- An `EnumProperty` with strings that do not match the core `Enum`.
- A property without `description`: an empty tooltip.
