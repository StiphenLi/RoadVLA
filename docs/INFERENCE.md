# Single-frame inference

Install RoadVLA and download the backbones and checkpoint using the [training guide](TRAINING.md). Use a front-camera image and the vehicle state at the image timestamp. The command can be given as `--command turn_right` or as text using `--text "Turn right"`.

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:USE_HUB_KERNELS = 'NO'
$env:DISABLE_KERNEL_MAPPING = '1'
& $python infer.py --config configs/trainval_oracle_balanced.yaml --checkpoint checkpoints/roadvla-oracle-epoch8.pt --image path/to/front.jpg --command turn_right --ego-x 412.8 --ego-y 1059.3 --ego-heading 1.57 --ego-speed 7.2 --device cuda --output outputs/inference/result.json --visualization outputs/inference/result.png
```

Replace the demonstration pose and speed with the values from your frame. Heading is in radians and speed is in metres per second. The JSON gives twelve ego-frame waypoints at 0.5-second intervals, with positive X forward and positive Y left. It includes predicted headings, speeds and uncertainty where supported by the checkpoint.

To replay the three fixed intersection cases for a trained run, use `python -m scripts.compare_intersections --run-dir outputs/trainval-oracle-balanced-10 --device cuda`. For a comparison with recorded trajectories, prepare the nuScenes manifests first.
