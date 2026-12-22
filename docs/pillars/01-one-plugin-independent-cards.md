# Pillar 1: One plugin, independent cards

## Problem

Someone with one image wants one install and one place to work. A set of plugins makes them learn how the pieces fit. A single screen that does everything grows without limit, and a change in one part breaks another.

## Rule

The project ships one Blender extension, `addons/wf_create/` (ADR 0008). Inside it the work is split into **cards** on a canvas: Image, Parts, Part, Views, 3D and Texture. Each card does one job, works on its own and only knows the others through its wires.

## How to apply

- A new feature is first a setting on an existing card. It becomes a new card only when it has its own input, its own result and its own Generate button.
- A card reads what is wired into it (`wired_image`, `card_mesh`), never the scene selection or another card by name.
- Any card can run alone. Play runs them in order through the same Generate buttons.
- A card without the input it needs says so in one line and stays idle.

## Example in the repository

`WF_CreateNodeTexture` in `addons/wf_create/canvas/cards.py` paints the mesh of the 3D card wired into it. `texture_blocked` names what is missing, and `addons/wf_create/operators/run_flow.py` presses each card's own button.

## Common mistakes

- A card that works only when Play started it.
- Two cards that must be run in a hidden order.
- A second extension for something that is one more step of the same flow.
