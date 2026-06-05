# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem

Detect out-of-distribution inputs when in-distribution training data contains spurious correlations. The ID task is supervised classification: each training sample has an input embedding and a class label. The detector must assign higher ID scores to held-out ID samples than to SP-OOD samples, which share spurious attributes with ID data but do not contain an ID class core feature.

The reusable benchmark in this workspace uses a controlled feature-space dataset with class-core, spurious, and irrelevant components. It preserves the SP-OOD challenge while avoiding unavailable large image assets.
