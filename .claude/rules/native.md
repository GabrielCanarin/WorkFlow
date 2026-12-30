---
paths:
  - "retopology_engine/native/**"
---

# Rule: Native code (C++)

| | |
|---|---|
| **Where** | `retopology_engine/native/` |
| **Name** | the area, then the subject: `rows_strips.cpp`. A header several files share has the subject alone: `side_table.h` |
| **Test** | through the Python function that calls it, in `tests/wf_create/`, with the mark `needs_engine` |
| **Header** | required |

## Responsibility

The searches and sums that are too slow in numpy. Python decides, C++ calculates. The start of a file name chooses the library it goes into; `CMakeLists.txt` needs no line for a new file.

| Files | Library | Used by |
|---|---|---|
| `engine_*.cpp` | `geometry` | `services/`, which do the same in Python where it is missing |
| `solid_*.cpp` | `voxels` | `services/solid.py`, which goes back to Blender where it is missing |
| every other `.cpp` | `reflow` | `reflow/`, which does not run without it (ADR 0019) |

## The same numbers everywhere

The quads depend on the last digit (ADR 0009), so a mesh may not depend on the computer, the compiler or the number of threads.

- No `-ffast-math` and no joined multiply and add: `CMakeLists.txt` sets the switches, for every file.
- A sum is always added in the same order. Threads write each result to a place of its own, and one thread adds them up.
- Nothing depends on the clock, on an address, on the order of a hash table or on chance. A limit counts work, never time.
- Equal candidates have a rule for which one wins: a comparison ends with a number of its own for each.
- Work is shared out with `parallel.h`. A thread is started with `helper_thread.h` and nothing else: on Windows a new one rounds powers and exponentials in another way.
- A change made for speed gives the same mesh, bit for bit, on real pieces.

## Required standard

- C++17, formatted by `clang-format` with the `.clang-format` of the folder, without a warning under `-Wall -Wextra`.
- Names as in `python.md`: whole words for what a thing is. Constants are `kLikeThis`, inside the function or class that uses them, with the unit in a comment.
- Everything but the handed-out functions is inside a nameless namespace, also in headers.
- Handed-out functions carry `API` (`api.h`), take plain numbers and pointers, and check nothing Python has checked already.
- Memory belongs to a container or an object. What outlives a call is an object behind a pointer from `<subject>_new`. Python gives it back to `<subject>_free` with `weakref.finalize` or in a `finally`.
- What a run needs to remember lives in an object of that run.
- Lists grow. When a search has to stop, its limit is a named constant with the reason beside it.
- What a mesh can hold is expected: two vertices in one place, a side without a length, an edge of three quads, a loose vertex, an open border, a list with nothing in it. Before a division, ask whether the divisor can be nought. Before a pointer is followed, ask whether the search can find nothing.
- It also compiles for Windows with mingw-w64: `long` has 32 bits there, `near`, `far` and `small` are macros of `windows.h`, and a `thread_local` with a constructor breaks.

## Canonical example

`retopology_engine/native/surface_search.cpp`, with its Python side in `addons/wf_create/reflow/native.py`:

```cpp
API void* surface_new(const double* points, int count, const int* triangles, int threads) {
    auto* tree = new TriangleTree;
    tree->build(vectors(points), count, triangles, threads);
    return tree;
}

API void surface_free(void* tree) {
    delete static_cast<TriangleTree*>(tree);
}
```

## Prohibited

- Variables that change and are global or `static`: two runs at a time would share them.
- `exit`, `abort`, writing to the screen, reading or writing files, reading the environment.
- A fixed table that is cut off without a word when it is full.
- An exception that leaves a handed-out function on purpose. An expected failure is told by a value the Python side turns into an exception.
- Copying a search that a header here has already.

## Checklist

- [ ] The test calls the Python function and was seen failing
- [ ] `uv run python scripts/build_retopology_engine.py --platform linux-x64 --platform windows-x64` compiles without a warning
- [ ] Same mesh with one thread and with eight
- [ ] A new function that gives back a pointer, or a number that is not whole, is named with its type where the library is opened
