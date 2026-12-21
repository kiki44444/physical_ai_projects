# Behavior cloning with MLP
## overview
Build a Behavior cloning model with MLP for pick and place (cube)

## Isaac Sim version
Isaac Sim 6.1

## demonstration dataset
- source (observation): 18 dim
  - joint_position 9
  - ee_position 3
  - cube_position 3
  - goal 3
- target: 4 dim
  - gripper movement: dx, dy, dz
  - gripper open/close

## model architecture
```mermaid
flowchart TD
    A["Observation (18)"] --> B

    B["hidden layer 1\n: Linear (18 → 256) + ReLU"]
    B --> C["hidden layer 2\n: Linear (256 → 256) + ReLU"]

    C --> D["Position Head (256 → 3)"]
    C --> E["Gripper Head (256 → 1)"]

    D --> F["dx, dy, dz"]
    E --> G["Open / Close score"]
```

## training
- BATCH_SIZE = 128
- EPOCHS = 50
- LR = 1e-3
- optimizer: Adam
  
## evaluation
1. closed-loop test
- At each control step, the policy receives an 18 dimensional observation including:
    - Robot joint positions (9)
    - End effector position (3)
    - Cube position (3)
    - Goal position (3)
- The policy predicts a cartesian displacement of the end effector and a binary gripper command.
- Policy execution
    - Physics simulation frequency: 60 Hz (1/60s per each physics step)
    - Policy inference frequency: 10 Hz (1/10s per each inference(control) step)
- Maximum displacement per axis: 0.025m per control step
- Motion controller: RMPFlow
- Evaluation metrics
    - Success rate: Percentage of episodes in which the cube reaches the goal within the distance threshold.
    - Final distance: L2 norm between the final cube position and the goal position in the x-y plane.
    - Mean final distance: average final distance across all evaluation episodes.
    - An episode is considered successful if the final XY distance is less than 0.05m.
* closed-loop: recevie the feedback from the simulation (aka. observation) and use it to determine the next actions