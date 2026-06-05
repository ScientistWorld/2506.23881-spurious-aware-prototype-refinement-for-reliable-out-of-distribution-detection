# Problem

Detect out-of-distribution inputs when in-distribution training data contains spurious correlations. The ID task is supervised classification: each training sample has an input embedding and a class label. The detector must assign higher ID scores to held-out ID samples than to SP-OOD samples, which share spurious attributes with ID data but do not contain an ID class core feature.

The reusable benchmark in this workspace uses a controlled feature-space dataset with class-core, spurious, and irrelevant components. It preserves the SP-OOD challenge while avoiding unavailable large image assets.

## Success Criteria

A successful method separates ID from SP-OOD samples with high AUROC and low FPR@95 while maintaining ID classification accuracy. Improvements should come from handling spurious correlations, not from using SP-OOD labels during training or changing the benchmark distribution.
