import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.assets import ASSET_DIR

FA_ROBOT_23DOF_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

FA_ROBOT_23DOF_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "waist_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

FA_ROBOT_23DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/fa_robot/urdf/fa_robot_23dof.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            ".*_hip_pitch_joint": -0.3,
            ".*_knee_joint": 0.5,
            ".*_ankle_pitch_joint": -0.2,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": -1.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": -1.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_joint",
            ],
            effort_limit_sim={
                "left_hip_pitch_joint": 320.0,
                "left_hip_roll_joint": 330.0,
                "left_hip_yaw_joint": 130.0,
                "left_knee_joint": 330.0,
                "right_hip_pitch_joint": 320.0,
                "right_hip_roll_joint": 330.0,
                "right_hip_yaw_joint": 130.0,
                "right_knee_joint": 330.0,
            },
            velocity_limit_sim={
                "left_hip_pitch_joint": 14.14,
                "left_hip_roll_joint": 12.88,
                "left_hip_yaw_joint": 14.66,
                "left_knee_joint": 12.88,
                "right_hip_pitch_joint": 14.14,
                "right_hip_roll_joint": 12.88,
                "right_hip_yaw_joint": 14.66,
                "right_knee_joint": 12.88,
            },
            stiffness={
                "left_hip_pitch_joint": 700.0,
                "left_hip_roll_joint": 700.0,
                "left_hip_yaw_joint": 500.0,
                "left_knee_joint": 700.0,
                "right_hip_pitch_joint": 700.0,
                "right_hip_roll_joint": 700.0,
                "right_hip_yaw_joint": 500.0,
                "right_knee_joint": 700.0,
            },
            damping={
                "left_hip_pitch_joint": 10.0,
                "left_hip_roll_joint": 10.0,
                "left_hip_yaw_joint": 5.0,
                "left_knee_joint": 10.0,
                "right_hip_pitch_joint": 10.0,
                "right_hip_roll_joint": 10.0,
                "right_hip_yaw_joint": 5.0,
                "right_knee_joint": 10.0,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
            ],
            effort_limit_sim={
                "left_ankle_pitch_joint": 120.0,
                "left_ankle_roll_joint": 120.0,
                "right_ankle_pitch_joint": 120.0,
                "right_ankle_roll_joint": 120.0,
            },
            velocity_limit_sim={
                "left_ankle_pitch_joint": 12.57,
                "left_ankle_roll_joint": 12.57,
                "right_ankle_pitch_joint": 12.57,
                "right_ankle_roll_joint": 12.57,
            },
            stiffness={
                "left_ankle_pitch_joint": 30.0,
                "left_ankle_roll_joint": 16.8,
                "right_ankle_pitch_joint": 30.0,
                "right_ankle_roll_joint": 16.8,
            },
            damping={
                "left_ankle_pitch_joint": 2.5,
                "left_ankle_roll_joint": 1.4,
                "right_ankle_pitch_joint": 2.5,
                "right_ankle_roll_joint": 1.4,
            },
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            effort_limit_sim={
                "waist_yaw_joint": 130.0,
                "waist_roll_joint": 120.0,
                "waist_pitch_joint": 120.0,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 14.66,
                "waist_roll_joint": 12.57,
                "waist_pitch_joint": 12.57,
            },
            stiffness={
                "waist_yaw_joint": 300.0,
                "waist_roll_joint": 200.0,
                "waist_pitch_joint": 200.0,
            },
            damping={
                "waist_yaw_joint": 5.0,
                "waist_roll_joint": 4.0,
                "waist_pitch_joint": 4.0,
            },
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 181.0,
                ".*_shoulder_roll_joint": 181.0,
                ".*_shoulder_yaw_joint": 136.0,
                ".*_elbow_joint": 136.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 4.15,
                ".*_shoulder_roll_joint": 4.15,
                ".*_shoulder_yaw_joint": 4.15,
                ".*_elbow_joint": 4.15,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 60.0,
                ".*_shoulder_roll_joint": 20.0,
                ".*_shoulder_yaw_joint": 10.0,
                ".*_elbow_joint": 10.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 1.5,
                ".*_shoulder_yaw_joint": 1.0,
                ".*_elbow_joint": 1.0,
            },
        ),
    },
)

FA_ROBOT_23DOF_ACTION_SCALE = {}
for actuator in FA_ROBOT_23DOF_CFG.actuators.values():
    effort_limit = actuator.effort_limit_sim
    stiffness = actuator.stiffness
    names = actuator.joint_names_expr
    if not isinstance(effort_limit, dict):
        effort_limit = {name: effort_limit for name in names}
    if not isinstance(stiffness, dict):
        stiffness = {name: stiffness for name in names}
    for name in names:
        if name in effort_limit and name in stiffness and stiffness[name]:
            FA_ROBOT_23DOF_ACTION_SCALE[name] = 0.25 * effort_limit[name] / stiffness[name]
