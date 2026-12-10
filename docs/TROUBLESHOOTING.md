# Troubleshooting

- **CUDA is unavailable.** Activate the intended environment and check `torch.cuda.is_available()` and `torch.version.cuda`. Install a compatible CUDA build of both torch and torchvision.
- **The checkpoint cannot be written.** A full checkpoint is about 3.5 GB, and saving uses a temporary file on the destination volume. Leave room for the retained checkpoints and a temporary file. Resume with the last complete checkpoint.
- **Image or map paths are missing.** Set `data.root` to the directory containing `v1.0-trainval`, `samples/CAM_FRONT` and `maps/expansion`. Run both dataset verification commands.
- **Optional Hugging Face kernel unavailable offline.** Set `USE_HUB_KERNELS=NO` and `DISABLE_KERNEL_MAPPING=1` before starting Python.
- **A download was interrupted.** Rerun the same Hugging Face command with the same local directory, or resume the official archives with the selective loader. Hugging Face Xet can be disabled with `HF_HUB_DISABLE_XET=1` if the standard HTTP download works better on your network.
- **The GPU runs out of memory.** Lower the physical batch size and increase gradient accumulation to keep the same effective batch size. If using the balanced sampler, remember that a batch smaller than five cannot contain all five categories.
