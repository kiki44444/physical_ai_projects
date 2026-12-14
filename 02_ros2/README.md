## 05_pick_and_place
explored the simplest pick and place task

##  06_ros2_publish
publish the robot states
- ROS2: a communication infra for exchanging robot info between software components
- node: software component, in this code it's a ros2 node
- publisher: publish jointstate messages
- Topic: a channel where the messages are transmitted. ex) /joint_state
- jointstates message: contains
    - header: header
    - name: joint name
    - position: joint position
    - joint velocities
    - effort
- For example,
Publisher (node A: franka_publisher) --- jointstates ----> Topic -------> Subscriber (node C: robot vision)

##  07_ros2_command
- Subscriber: listen to the Topic (/joint_command) and execute a callback.

## 08_tasks/
1. precise_placement.py
    - Goal: move a cuboid(block) to the target pos

* block vs cube
    - block: rectangular planes 10 x 4 x 2 cm
    - cube: 3 x 3 x 3 cm