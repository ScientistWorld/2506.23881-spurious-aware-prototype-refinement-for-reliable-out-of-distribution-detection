# Problem

Detect out-of-distribution (OOD) inputs when the in-distribution (ID) training
data contains spurious correlations.

The ID task is supervised classification on frozen, pretrained feature
embeddings: every training sample is an embedding with a class label. Within
each class most samples share one "spurious" attribute (for example the
background a bird is photographed on), which is predictive of the class during
training but is not what defines it. No group / attribute labels, no OOD
examples and no validation data are given.

At test time the detector receives held-out embeddings and must return, for
every row, (a) an ID score, higher meaning more in-distribution, and (b) a
predicted ID class. The hardest OOD samples are *spurious OOD* (SP-OOD): they
carry the familiar spurious attributes of ID data but none of the class-defining
content (a background without the bird, a bird family never seen in training on
the usual backgrounds). A detector that leans on the spurious attributes accepts
them as ID.

## Settings

- Real image features: frozen ImageNet ResNet-50 (2048-d) embeddings of
  Waterbirds images (land/water birds at 90% bird-background correlation) with
  SP-OOD = Places scenes of the same backgrounds without a bird.
- Real multi-class features: 18 bird families from the same images, with two
  further families held out as SP-OOD (leave-2-out), many held-out pairs.
- Controlled synthetic features (64-d): class-core + spurious + irrelevant
  components, two classes x two spurious attributes at ~90% correlation, SP-OOD
  = unseen cores on familiar spurious attributes.

## Success Criteria

A better method separates held-out ID samples from SP-OOD samples better
(higher AUROC and AUPR-in, lower FPR at 95% ID acceptance) on all three
settings, scores each row independently of the other evaluation rows, and keeps
ID classification at least about as good as a nearest-class-mean classifier.
