# Video benchmark: owner's labelling notes

Written by the owner from watching each clip in `data/raw/benchmark/` (with the one-frame-per-second sheets as an aid), before any model was run on these clips. The intervals in `video_benchmark.csv` were transcribed from these notes.

## Owner's original notes (verbatim)

"fixed_1: 3 to 7 standing, the rest is walking / fixed_2: all walking no standing / moving_1: 6 to 12 and 17 to 21 standing, 0 to 4 and 14 to 17 walking / moving_2: 0 to 7 walking, 8 and 9 standing still, 10-11 walking again, 12 to 15 walking, 16 is standing, 17 to 23 walking"

## How whole seconds became intervals

Each interval covers start_s <= t < end_s (t = frame index / fps).

- "a to b" became the interval [a, b). Example: "3 to 7 standing" became 3-7, so second 7 itself (7.0-8.0) belongs to the next interval or is unlabelled.
- Single whole seconds n became [n, n + 1). Example: "8 and 9 standing still" became 8-10; "16 is standing" became 16-17.
- Adjacent walking parts were joined: "10-11 walking again, 12 to 15 walking" became 10-15.
- "The rest" and "all" run to the end of the clip: fixed_1 walking 7-11.1 (clip length 11.10 s); fixed_2 walking 0-32.97 (clip length 32.97 s).
- Times not covered by any interval are unlabelled and not evaluated: moving_1 4-6, 12-14 and after 21 s; moving_2 7-8, 15-16 and after 23 s.
- Boundaries are whole seconds, so they are approximate; the evaluation excludes 0.5 s either side of every label change (D10).
