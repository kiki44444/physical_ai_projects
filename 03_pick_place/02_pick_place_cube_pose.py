from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": False, "width": 1280, "height": 720})

import numpy as np
from omni.isaac.core import World
from omni.isaac.core.objects import DynamicCuboid
from omni.isaac.core.prims import XFormPrim
from omni.isaac.core.utils.rotations import euler_angles_to_quat
from omni.isaac.franka import Franka
from omni.isaac.franka.controllers import RMPFlowController

# config
CUBE_SIZE = 0.05
CUBE_START = np.array([0.50, 0.00, CUBE_SIZE / 2.0])
TARGET_POSITION = np.array([0.40, 0.30, CUBE_SIZE / 2.0])

GRASP_TARGET_Z = 0.025

PRE_GRASP_Z = 0.20
LIFT_TARGET_Z = 0.25
PRE_PLACE_Z = 0.25

SUCCESS_TOLERANCE = 0.08

# world
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

# franka
franka_url = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka.usd"
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka", usd_path=franka_url))

# cube
cube = world.scene.add(DynamicCuboid(prim_path="/World/Cube", name="cube", position=CUBE_START, scale=np.array([CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]), mass=0.05))
world.reset()

from omni.isaac.core.utils.viewports import set_camera_view
set_camera_view(eye=np.array([1.5, 1.5, 1.2]), target=np.array([0.45, 0.15, 0.1]), camera_prim_path="/OmniverseKit_Persp",)

for _ in range(100):
    world.step(render=True)

# robot ref
hand = XFormPrim(prim_path="/World/Franka/panda_hand")
left_finger = XFormPrim(prim_path="/World/Franka/panda_leftfinger")
right_finger = XFormPrim(prim_path="/World/Franka/panda_rightfinger")

# controller
controller = RMPFlowController(name="franka_controller", robot_articulation=franka)

# orientation
top_down_orientation = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))

print("TASK: PICK & PLACE (cube)")
print("Target ori:", np.round(top_down_orientation, 4))
print("Start pos:", CUBE_START)
print("Target pos:",TARGET_POSITION)

# helpers
def get_finger_positions():
    left_pos, _ = left_finger.get_world_pose()
    right_pos, _ = right_finger.get_world_pose()
    return (left_pos.copy(), right_pos.copy())

def get_gripper_center():
    left_pos, right_pos = get_finger_positions()
    return (left_pos + right_pos) / 2.0

def get_finger_separation():
    left_pos, right_pos = get_finger_positions()
    return np.linalg.norm(left_pos - right_pos)

# MOVE
def move_to(target, steps=300,):
    target = np.asarray(target, dtype=np.float32,)
    for _ in range(steps):
        action = controller.forward(target_end_effector_position=target, target_end_effector_orientation=top_down_orientation,)
        franka.apply_action(action)
        world.step(render=True)

    center = get_gripper_center()
    error = np.linalg.norm(center[:2] - target[:2])
    print("RMPFlow target:", np.round(target, 4))
    print("Gripper center:", np.round(center, 4))
    print("XY error:", f"{error:.4f} m")

# GRIPPER
def open_gripper(steps=200,):
    franka.gripper.open()
    for _ in range(steps):
        world.step(render=True)

def close_gripper(steps=300,):
    franka.gripper.close()
    for _ in range(steps):
        world.step(render=True)

pre_grasp = np.array([CUBE_START[0], CUBE_START[1], PRE_GRASP_Z])
grasp_position = np.array([CUBE_START[0], CUBE_START[1], GRASP_TARGET_Z])
lift_position = np.array([CUBE_START[0], CUBE_START[1], LIFT_TARGET_Z])
pre_place = np.array([TARGET_POSITION[0], TARGET_POSITION[1], PRE_PLACE_Z])

print("1. OPEN GRIPPER")
open_gripper(steps=200)
print("Finger separation:", f"{get_finger_separation():.4f} m")

print("1. PRE-GRASP")
move_to(pre_grasp, steps=400,)

print("2. DESCEND")
move_to(grasp_position, steps=400,)

print("3. CLOSE GRIPPER")
close_gripper(steps=300)
closed_separation = (get_finger_separation())
print("Closed finger separation:", f"{closed_separation:.4f} m")
print("4. LIFT")
cube_before_lift, _ = cube.get_world_pose()
cube_before_lift = cube_before_lift.copy()
move_to(lift_position, steps=500)
for _ in range(100):
    world.step(render=True)
cube_after_lift, _ = cube.get_world_pose()
cube_after_lift = cube_after_lift.copy()
vertical_lift = cube_after_lift[2] - cube_before_lift[2]
print("Cube before lift:", np.round(cube_before_lift, 4))
print("Cube after lift:", np.round(cube_after_lift, 4))
print("Vertical lift:", f"{vertical_lift:.4f} m")

if vertical_lift < 0.03:
    print("GRASP FAILED — ABORTING PICK & PLACE")
    simulation_app.close()
    raise SystemExit

print("GRASP CONFIRMED")
gripper_center = get_gripper_center()
cube_position, _ = cube.get_world_pose()
cube_relative_to_gripper = cube_position - gripper_center

print("5. MOVE ABOVE TARGET")
move_to(pre_place, steps=600,)
for _ in range(100):
    world.step(render=True)

# Empirical relation from calibration:
#
# actual gripper center Z
#     ~= RMPFlow target Z + offset
#
# Measure that offset at the current safe pose rather than hardcoding

current_center = get_gripper_center()
controller_center_z_offset = current_center[2] - pre_place[2]

# i want:
#
# cube center Z = TARGET_POSITION[2]
#
# cube_z =
#     gripper_center_z
#     + cube_relative_to_gripper_z
#
# Therefore:
#
# desired gripper center z =
#     target cube z
#     - cube relative z

desired_gripper_center_z = (TARGET_POSITION[2] - cube_relative_to_gripper[2])

# Convert desired actual gripper-center height
# back into RMPFlow target height.

place_target_z = desired_gripper_center_z - controller_center_z_offset

print("6. LOWER TO PLACE")
place_position = np.array([TARGET_POSITION[0], TARGET_POSITION[1], place_target_z])
move_to(place_position, steps=450,)
for _ in range(100):
    world.step(render=True)

# STEP 7 — RELEASE
print("7. RELEASE")
open_gripper(steps=300)
for _ in range(300):
    world.step(render=True)

cube_after_release, _ = cube.get_world_pose()
print("Cube after release:", np.round(cube_after_release, 4))

print("8. RETREAT")
retreat = np.array([TARGET_POSITION[0], TARGET_POSITION[1], PRE_PLACE_Z])
move_to(retreat, steps=400,)

for _ in range(200):
    world.step(render=True)

# evaluation
cube_final_pos, cube_final_ori = cube.get_world_pose()
xy_error = np.linalg.norm(cube_final_pos[:2] - TARGET_POSITION[:2])
xyz_error = np.linalg.norm(cube_final_pos - TARGET_POSITION)
success = (xy_error < SUCCESS_TOLERANCE)

print("FINAL RESULT")
print("Cube start:", np.round(CUBE_START, 4))
print("Cube final:", np.round(cube_final_position, 4))
print("Target:", np.round(TARGET_POSITION, 4))
print("XY error:", f"{xy_error:.4f} m")
print("XYZ error:", f"{xyz_error:.4f} m")
print("Tolerance:", f"{SUCCESS_TOLERANCE:.4f} m")
print("SUCCESS:", success)
print("Task finished.")

while simulation_app.is_running():
    world.step(render=True)

simulation_app.close()
