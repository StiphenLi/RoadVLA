"""Capture one synchronized six-view observation from an isolated CARLA instance.

Run in the CARLA client environment. The simulator is never connected to a
physical vehicle. The predictor is run separately in the RoadVLA environment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import queue
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

# x forward, y right, z up in Unreal, with horizontal FOV in degrees.
RIG = {
    "CAM_FRONT": (1.35, 0.0, 0.0, 80),
    "CAM_FRONT_LEFT": (0.9, -0.55, -55.0, 80),
    "CAM_FRONT_RIGHT": (0.9, 0.55, 55.0, 80),
    "CAM_BACK": (-1.25, 0.0, 180.0, 110),
    "CAM_BACK_LEFT": (-0.65, -0.55, -110.0, 80),
    "CAM_BACK_RIGHT": (-0.65, 0.55, 110.0, 80),
}


def calibration(ego_inverse, camera_world, width, height, fov):
    """Project right/down/forward camera axes into forward/left/up ego axes."""
    focal = width / (2 * math.tan(math.radians(fov) / 2))
    camera_to_unreal = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    tf = (
        np.diag([1, -1, 1, 1])
        @ np.asarray(ego_inverse)
        @ np.asarray(camera_world)
        @ camera_to_unreal
    )
    return dict(
        width=width,
        height=height,
        intrinsic=[[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
        ego_from_camera=tf.tolist(),
    )


def synchronized_frame(q, frame):
    deadline = time.monotonic() + 15
    while True:
        image = q.get(timeout=max(0.01, deadline - time.monotonic()))
        if image.frame == frame:
            return image
        if image.frame > frame or time.monotonic() >= deadline:
            raise RuntimeError(f"Missing camera capture for tick {frame}")


def capture(carla, world, output, spawn):
    world.set_weather(carla.WeatherParameters.ClearNoon)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    bp = world.get_blueprint_library()
    start = world.get_map().get_spawn_points()[spawn]
    ego = world.spawn_actor(bp.find("vehicle.tesla.model3"), start)
    cameras = {}
    try:
        for _ in range(25):
            world.tick(10.0)
        for name, (x, y, yaw, fov) in RIG.items():
            camera = bp.find("sensor.camera.rgb")
            for key, value in [("image_size_x", 800), ("image_size_y", 450), ("fov", fov)]:
                camera.set_attribute(key, str(value))
            transform = carla.Transform(carla.Location(x=x, y=y, z=1.75), carla.Rotation(yaw=yaw))
            sensor = world.spawn_actor(camera, transform, attach_to=ego)
            q: queue.Queue = queue.Queue()
            cameras[name] = (sensor, q)
            sensor.listen(q.put)
        ego.set_target_velocity(ego.get_transform().get_forward_vector() * 6.0)
        for _ in range(12):
            frame = world.tick(10.0)
            images = {name: synchronized_frame(q, frame) for name, (_, q) in cameras.items()}
        snap = world.get_snapshot()
        if snap.frame != frame:
            raise RuntimeError("Unexpected CARLA tick")
        stamp = round(snap.timestamp.elapsed_seconds * 1e6)
        tf = ego.get_transform()
        acc = ego.get_acceleration()
        fwd = tf.get_forward_vector()
        state = dict(
            speed_mps=ego.get_velocity().length(),
            acceleration_mps2=acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z,
            yaw_rate_rps=-math.radians(ego.get_angular_velocity().z),
            has_history=True,
        )
        views = {}
        for name, image in images.items():
            jpg = name + ".jpg"
            color = Image.frombytes(
                "RGBA", (image.width, image.height), bytes(image.raw_data), "raw", "BGRA"
            )
            color.convert("RGB").save(output / jpg, quality=95)
            views[name] = dict(
                image_path=jpg,
                timestamp_us=round(image.timestamp * 1e6),
                **calibration(
                    tf.get_inverse_matrix(),
                    image.transform.get_matrix(),
                    image.width,
                    image.height,
                    RIG[name][-1],
                ),
            )
        sample = dict(
            reference_timestamp_us=stamp,
            ego_pose=dict(
                x=tf.location.x, y=-tf.location.y, heading_radians=-math.radians(tf.rotation.yaw)
            ),
            ego_state=state,
            views=views,
        )
        (output / "views.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
        print(f"Captured {len(views)} cameras at tick {frame}, {state['speed_mps']:.2f} m/s")
    finally:
        for sensor, _ in cameras.values():
            with contextlib.suppress(RuntimeError):
                sensor.stop()
                sensor.destroy()
        ego.destroy()


def main():
    import carla

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--server", type=Path, required=True, help="Direct CARLA server binary, not a launcher"
    )
    p.add_argument("--port", type=int, default=29340)
    p.add_argument("--spawn", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("outputs/carla"))
    args = p.parse_args()
    for port in range(args.port, args.port + 3):
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", port))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runtime = out / "server"
    runtime.mkdir()
    server = args.server.resolve(strict=True)
    cmd = [
        str(server),
        "/Game/Carla/Maps/Town01",
        f"-carla-rpc-port={args.port}",
        "-RenderOffScreen",
        "-quality-level=Epic",
        "-nosound",
        "-unattended",
        "-nosplash",
        f"-userdir={runtime}",
        f"-abslog={runtime / 'carla.log'}",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=server.parent, creationflags=flags)
    try:
        deadline = time.monotonic() + 120
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=2):
                    pass
                time.sleep(2)
                client = carla.Client("127.0.0.1", args.port, 2)
                client.set_timeout(12.0)
                world = client.get_world()
                name = world.get_map().name
                print("Simulator map", name, flush=True)
                if name.split("/")[-1] not in {"Town01", "Town01_Opt"}:
                    world = client.load_world("Town01")
                break
            except (RuntimeError, OSError):
                print("Waiting for local CARLA...", flush=True)
                time.sleep(1)
        else:
            raise RuntimeError(f"Unable to start Town01, exit code {proc.poll()}")
        client.set_timeout(15.0)
        capture(carla, world, out, args.spawn)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
