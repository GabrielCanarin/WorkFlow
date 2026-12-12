# Pillar 4: Declared configuration

## Problem

A magic number in the middle of the code (default height, merge tolerance, texture resolution) is invisible to the user, is not saved in the file and changes differently in each place.

## Rule

Everything the user might want to tweak is a property declared in the stage's `PropertyGroup` (`Scene.wf_<stage>`), with name, description, default, limits and unit. Fixed options are an `Enum` in `core/`, and the property is generated from it.

## How to apply

- New configuration value: first the property in `properties.py`, then the test that uses it, then the code.
- A tweak for a single execution (shown in Redo) is an operator property; stage configuration belongs to the scene.
- A per-user preference (valid for every file) goes in `AddonPreferences`, only when one exists.

## Example in the repository

`addons/wf_reference/properties.py` declares `target_height` (length unit), `opacity` (0 to 1 factor) and `view` (generated from `View` in `core/framing.py`). The test `test_import_image_applies_scene_settings` proves the operator honors all three.

## Common mistakes

- `default=2.0` repeated in the operator and in the property.
- An `EnumProperty` with strings that do not match the core `Enum`.
- A property without `description`: an empty tooltip.
