# Architecture

The planning interface accepts one front-camera RGB image, a navigation command and the current ego state. SigLIP encodes the image, Qwen encodes text, and learned latent queries fuse both modalities with an ego-state embedding. The trajectory decoder uses time-conditioned queries to predict signed XY displacements. Cumulative summation yields twelve points at 0.5-second intervals in the ego coordinate frame.

The base profile freezes SigLIP and trains the final two Qwen blocks, the fusion layers and the action head. The action head also predicts uncertainty and auxiliary controls. The trajectory objective uses valid waypoints, endpoint, heading, speed, smoothness and control terms. A separate option adds an error on cumulative traveled distance.

Evaluation reports ADE, FDE, endpoint misses, command compliance and kinematic diagnostics. [Dataset and command provenance](DATASET.md) explains how the recorded target and the navigation input are constructed.
