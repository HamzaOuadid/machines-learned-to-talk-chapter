# Standalone post: "You can build a real transformer in ~200 lines of NumPy"

A single chapter adapted from *How the Machines Learned to Talk* (a 34-chapter, ~137,000-word AI course) into a standalone, shareable technical post — written so a reader with zero context on the rest of the course can land on it from a search or a link, understand it end to end, verify every claim by running the code themselves, and (if they want the full depth behind it) follow a link back to the course.

**Read it:** [post.md](post.md)

## Why this chapter

The course's flagship chapter — "Build a GPT" — has the strongest standalone hook of the 34: a complete transformer language model, trained from scratch in pure NumPy, with a training run and generated text that are real, reproducible output rather than a mockup. It also contains a genuinely interesting honest finding (a claim about positional encoding that the book's own verification process caught as wrong) which is exactly the kind of thing that travels well outside a course paywall — a specific, checkable, slightly contrarian result, not a generic explainer.

In its original form the chapter assumes chapters 11, 17, and 18 (the autograd engine, attention, and the transformer block, each built up gradually as teaching material with worked exercises). This adaptation:

- Rewrites the opening to state the hook and the problem directly, with no reference to earlier chapters
- Inlines the three actual code files needed to run the example standalone (nothing paraphrased — this is the real, executed source, lightly cleaned of one leftover draft line that didn't affect behavior, re-verified identical after the cleanup)
- Cuts the in-course scaffolding that only makes sense inside the course (the numbered "Lesson" exercises, the chapter-to-chapter cross-references) while keeping the "Honest Part" section intact, per the course's own honesty contract
- Closes with a clear link back to the full course for readers who want the derivations and the other 33 chapters

## What's verified, not just asserted

Every number and every code snippet in [post.md](post.md) was actually executed on this machine before writing:

- `code/train_gpt.py` — the exact training run in the post. Run it: `pip install numpy && python code/train_gpt.py`. It reproduces the same loss curve and the same generated text shown in the post (verified byte-for-byte identical against the course's original file before and after the cleanup described above).
- `code/verify_gradients.py` — an independent gradient check (different random inputs than the course's own check) confirming the backward passes are mathematically correct: `python code/verify_gradients.py`. Result on this machine: max absolute error `3.66e-11` against numerical differentiation.

No API key, no GPU, no external service. `numpy` is the only dependency.

## Status and next step

This is a finished, ready-to-publish draft. **It has not been posted anywhere yet** — actually publishing to a public platform (e.g. dev.to, or theia-ltd.com per the source course's publication plan) is a distinct, externally-visible action and is left for a deliberate decision on where/when to publish, rather than done automatically here. `post.md` is already formatted in plain Markdown, which both platforms accept directly.

## License

The written post ([post.md](post.md)) is adapted from *How the Machines Learned to Talk*, which documents CC BY-NC-SA 4.0 as its intended license — free to read and share with attribution, non-commercial, share-alike. This adaptation follows the same terms; see [LICENSE](LICENSE). The three code files are the course's own verified, executed source (`code/autograd.py`, `code/gpt.py`, `code/train_gpt.py`), reproduced here for standalone runnability, plus one new file (`code/verify_gradients.py`) written for this adaptation's independent verification.
