from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from whole_body_tracking.robots.fa_robot import (
    FA_ROBOT_23DOF_ACTION_SCALE,
    FA_ROBOT_23DOF_BODY_NAMES,
    FA_ROBOT_23DOF_CFG,
)
from whole_body_tracking.tasks.tracking.config.fa_robot_23dof.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


@configclass
class FARobot23DOFFlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FA_ROBOT_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = FA_ROBOT_23DOF_ACTION_SCALE

        self.commands.motion.anchor_body_name = "waist_pitch_link"
        self.commands.motion.body_names = FA_ROBOT_23DOF_BODY_NAMES

        self.events.base_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names="waist_pitch_link")
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces",
            body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$"],
        )


@configclass
class FARobot23DOFFlatWoStateEstimationEnvCfg(FARobot23DOFFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class FARobot23DOFFlatLowFreqEnvCfg(FARobot23DOFFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
