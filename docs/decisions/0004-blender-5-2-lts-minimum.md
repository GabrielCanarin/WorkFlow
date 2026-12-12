# ADR 0004: Blender 5.2 LTS as the minimum version

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

The extensions format has existed since Blender 4.2. Between 4.2 and 5.x the API and Python changed (3.11 to 3.13). Supporting every version means testing several of them and avoiding newer APIs. The current LTS is 5.2, released in July 2026 and supported until July 2028; the latest release is 5.3.

## Decision

Every stage declares `blender_version_min = "5.2.0"`. The test environment uses `bpy==5.2.*`. `tests/test_manifests.py` enforces the same minimum everywhere.

## Alternatives considered

### Minimum 4.2 (first version with extensions)

- **Pros:** reaches people still on 4.x.
- **Cons:** two Python and API lines to test; a new project with no legacy users.
- **Why not:** compatibility cost without demand.

### Always the latest version (5.3)

- **Pros:** newer APIs.
- **Cons:** studios and artists tend to stay on the LTS.
- **Why not:** the LTS gives two years of stability.

## Consequences

- **Positive:** a single target, tested in CI; current API and Python.
- **Negative:** people on 4.x cannot install the extensions.

## How to revert

Lower `blender_version_min` in the manifests and in the test, and add a CI matrix with the older version's `bpy`.
