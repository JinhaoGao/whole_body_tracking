"""Convert a retargeted fa_robot pkl motion into the npz format used by tracking training."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Convert retargeted pkl motion to tracking npz motion.")
parser.add_argument("--input_file", type=str, required=True, help="Path to the input pkl motion.")
parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help=(
        "Path to the output npz. Defaults to "
        "artifacts/fa_robot_23dof/{input_stem}/motion.npz."
    ),
)
parser.add_argument("--robot", type=str, default="fa_robot_23dof", choices=["fa_robot_23dof"])
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help=(
        "Frame range: START END, both inclusive and 1-indexed. "
        "If omitted, all frames are converted."
    ),
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_apply

from whole_body_tracking.robots.fa_robot import FA_ROBOT_23DOF_CFG, FA_ROBOT_23DOF_JOINT_NAMES


@configclass
class PklToNpzSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    robot: ArticulationCfg = FA_ROBOT_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class PklMotion:
    def __init__(self, motion_file: str, frame_range: tuple[int, int] | None, device: str):
        self.motion_file = Path(motion_file)
        with self.motion_file.open("rb") as f:
            self.data = pickle.load(f)
        self.device = device
        self._load(frame_range)

    def _load(self, frame_range: tuple[int, int] | None):
        required_keys = ["root_pos", "root_rot", "root_vel", "root_rot_vel", "dof_pos", "dof_vel", "fps"]
        missing_keys = [key for key in required_keys if key not in self.data]
        if missing_keys:
            raise KeyError(f"Missing pkl keys: {missing_keys}")

        slc = slice(None)
        if frame_range is not None:
            start, end = frame_range
            if start < 1 or end < start:
                raise ValueError(f"Invalid frame_range: {frame_range}")
            slc = slice(start - 1, end)

        meta = self.data.get("meta") or {}
        self.joint_names = meta.get("joint_names") or FA_ROBOT_23DOF_JOINT_NAMES
        self.fps = float(self.data["fps"])

        self.root_pos = torch.tensor(self.data["root_pos"][slc], dtype=torch.float32, device=self.device)
        root_rot = torch.tensor(self.data["root_rot"][slc], dtype=torch.float32, device=self.device)
        root_rot_order = (meta.get("root_quat_order") or meta.get("root_rot_convention") or "xyzw").lower()
        if root_rot_order == "xyzw":
            root_rot = root_rot[:, [3, 0, 1, 2]]
        elif root_rot_order != "wxyz":
            raise ValueError(f"Unsupported root quaternion order: {root_rot_order}")
        self.root_rot = root_rot

        self.root_lin_vel = torch.tensor(self.data["root_vel"][slc], dtype=torch.float32, device=self.device)
        root_ang_vel = torch.tensor(self.data["root_rot_vel"][slc], dtype=torch.float32, device=self.device)
        root_ang_vel_space = (meta.get("root_ang_vel_space") or "world").lower()
        if root_ang_vel_space in {"local", "body"}:
            root_ang_vel = quat_apply(self.root_rot, root_ang_vel)
        elif root_ang_vel_space != "world":
            raise ValueError(f"Unsupported root angular velocity space: {root_ang_vel_space}")
        self.root_ang_vel = root_ang_vel

        self.dof_pos = torch.tensor(self.data["dof_pos"][slc], dtype=torch.float32, device=self.device)
        self.dof_vel = torch.tensor(self.data["dof_vel"][slc], dtype=torch.float32, device=self.device)
        if self.dof_pos.shape != self.dof_vel.shape:
            raise ValueError(f"dof_pos/dof_vel shape mismatch: {self.dof_pos.shape} vs {self.dof_vel.shape}")
        if self.dof_pos.shape[1] != len(self.joint_names):
            raise ValueError(
                f"dof width ({self.dof_pos.shape[1]}) does not match joint_names ({len(self.joint_names)})"
            )

    @property
    def num_frames(self) -> int:
        return self.dof_pos.shape[0]


def _default_output_path(input_file: str) -> Path:
    input_path = Path(input_file)
    return Path("artifacts") / "fa_robot_23dof" / input_path.stem / "motion.npz"


def _read_motion_fps(input_file: str) -> float:
    with Path(input_file).open("rb") as f:
        data = pickle.load(f)
    return float(data["fps"])


def _validate_log(log: dict[str, np.ndarray], robot: Articulation):
    expected = {
        "joint_pos": (robot.num_joints,),
        "joint_vel": (robot.num_joints,),
        "body_pos_w": (robot.num_bodies, 3),
        "body_quat_w": (robot.num_bodies, 4),
        "body_lin_vel_w": (robot.num_bodies, 3),
        "body_ang_vel_w": (robot.num_bodies, 3),
    }
    for key, trailing_shape in expected.items():
        value = log[key]
        if value.shape[1:] != trailing_shape:
            raise ValueError(f"{key} has shape {value.shape}, expected (*, {trailing_shape})")
        if not np.isfinite(value).all():
            raise ValueError(f"{key} contains non-finite values")
    quat_norm = np.linalg.norm(log["body_quat_w"].reshape(-1, 4), axis=-1)
    if np.max(np.abs(quat_norm - 1.0)) > 1.0e-3:
        raise ValueError("body_quat_w contains non-normalized quaternions")


def run_converter(sim: SimulationContext, scene: InteractiveScene):
    motion = PklMotion(args_cli.input_file, args_cli.frame_range, sim.device)
    robot: Articulation = scene["robot"]
    robot_joint_indexes = robot.find_joints(motion.joint_names, preserve_order=True)[0]

    output_file = (
        Path(args_cli.output_file) if args_cli.output_file is not None else _default_output_path(args_cli.input_file)
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    log: dict[str, list[np.ndarray] | np.ndarray] = {
        "fps": np.array([motion.fps], dtype=np.float32),
        "joint_pos": [],
        "joint_vel": [],
        "body_pos_w": [],
        "body_quat_w": [],
        "body_lin_vel_w": [],
        "body_ang_vel_w": [],
    }

    for frame_id in range(motion.num_frames):
        if not simulation_app.is_running():
            break

        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion.root_pos[frame_id].unsqueeze(0)
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion.root_rot[frame_id].unsqueeze(0)
        root_states[:, 7:10] = motion.root_lin_vel[frame_id].unsqueeze(0)
        root_states[:, 10:] = motion.root_ang_vel[frame_id].unsqueeze(0)
        robot.write_root_state_to_sim(root_states)

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion.dof_pos[frame_id].unsqueeze(0)
        joint_vel[:, robot_joint_indexes] = motion.dof_vel[frame_id].unsqueeze(0)
        robot.write_joint_state_to_sim(joint_pos, joint_vel)

        sim.render()
        scene.update(sim.get_physics_dt())

        log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
        log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
        log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
        log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
        log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
        log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())

    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        log[key] = np.stack(log[key], axis=0)

    _validate_log(log, robot)
    np.savez(output_file, **log)
    print(f"[INFO]: Converted {motion.num_frames} frames from {args_cli.input_file}")
    print(f"[INFO]: Motion saved to {output_file}")
    print(f"[INFO]: Robot joints: {robot.num_joints}, bodies: {robot.num_bodies}, fps: {motion.fps:g}")


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / _read_motion_fps(args_cli.input_file)
    sim = SimulationContext(sim_cfg)

    scene_cfg = PklToNpzSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO]: Setup complete...")
    run_converter(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
