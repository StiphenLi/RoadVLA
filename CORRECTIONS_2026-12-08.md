# RoadVLA correction history

This file describes historical single-camera changes. The current six-camera architecture,
collision objective and command-supervision contracts are documented in
[the architecture guide](docs/ARCHITECTURE.md) and [the dataset guide](docs/DATASET.md).

The December 8 corrections introduced signed trajectory decoding, versioned checkpoints, navigation-command provenance and offline regression checks. The December 10 updates added indexed map queries, a fallback for missing lane links, progress during image validation, balanced maneuver sampling, commands derived from recorded motion, checkpoint initialization for fine-tuning, and optional longitudinal and cumulative-distance objectives.

See the [legacy checkpoint guide](docs/LEGACY_CHECKPOINT.md) for the old release.
