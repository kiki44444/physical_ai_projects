from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": True})

import numpy as np
from omni.isaac.core.utils.types import ArticulationAction

# ROS2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

rclpy.init()
node = Node("franka_joint_state_publisher")

# publisher
publisher = node.create_publisher(JointState, "/joint_states", 10)

# latest command received from ROS2
target_joint_positions = None

def joint_command_callback(msg):
    """
    convert the received joint pos from a ros2 msg into np array
    """
    global target_joint_positions
    target_joint_positions = np.array(msg.position)
    print("Received joint command:", target_joint_positions, flush=True)

# subscriber
joint_command_subscriber = node.create_subscription(JointState,"/joint_command", joint_command_callback, 10)

from omni.isaac.core import World
from omni.isaac.franka import Franka

world = World(stage_units_in_meters=1.0)
franka_url = (
    "http://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/4.0/Isaac/Robots/Franka/franka.usd"
)
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka", usd_path=franka_url))
world.reset()

print("Initial joint positions:",franka.get_joint_positions(), flush=True)
joint_names = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7", "panda_finger_joint1", "panda_finger_joint2"]

# ROS2 loop
count = 0
while simulation_app.is_running():
    # get ros2 messages, process the callback of subscriber
    rclpy.spin_once(node, timeout_sec=0)
    # apply command
    if target_joint_positions is not None:
        action = ArticulationAction(joint_positions=target_joint_positions)
        franka.apply_action(action)
    world.step(render=False)
    # read actual Franka joint positions
    positions = franka.get_joint_positions()
    # Publish /joint_states
    msg = JointState()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.name = joint_names
    msg.position = positions.tolist()
    # publish msg to the topic
    publisher.publish(msg)
    if count % 500 == 0:
        print("Current joints:", np.round(positions, 4), flush=True)
    count += 1

# shutdown
print("Shutting down...", flush=True)
node.destroy_node()
rclpy.shutdown()

simulation_app.close()