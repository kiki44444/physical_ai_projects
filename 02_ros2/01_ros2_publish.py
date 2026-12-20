from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": True})

# ROS2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# initialize ROS 2 communication
rclpy.init()

# create a ros2 node
node = Node("franka_publisher")

# create a ROS2 publisher
# publish messages to /joint_states with a queue depth of 10
publisher = node.create_publisher(JointState, "/joint_states", 10)

from omni.isaac.core import World
from omni.isaac.franka import Franka

world = World(stage_units_in_meters=1.0)
franka_url = (
    "http://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/4.0/Isaac/Robots/Franka/franka.usd"
)
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka", usd_path=franka_url))

world.reset()

# LOOP
count = 0
while simulation_app.is_running():
    world.step(render=False)

    # current joint configs
    positions = franka.get_joint_positions()

    # create a msg
    msg = JointState()
    # time stamp indicating when the state data was recorded
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.name = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7", "panda_finger_joint1", "panda_finger_joint2",]
    msg.position = positions.tolist()

    # publish (msg to the Topic)
    publisher.publish(msg)
    # check for pending callbacks
    rclpy.spin_once(node, timeout_sec=0)

    if count % 100 == 0:
        print("PUBLISHED:", positions, flush=True)
    count += 1