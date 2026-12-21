# Transformer policy for pick and place
## overview
franka panda pick and place task with transformer

## Isaac sim version
isaac sim 6.1

## demonstration dataset
100  expert demonstrations.
- observation:
  - visual obs: (224, 224, 3)
  - robot state and goal: 15 dim
    - joint_position : 9
    - ee_position : 3
    - action: EE target displacement and binary(open/close) gripper state
- target: 4 dim
  - gripper movement (displacement): dx, dy, dz
  - gripper open/close
  
## Task

1. Observe the robot and a cube at a randomized starting position.
2. Move the end effector toward the cube.
3. Descend and close the gripper.
4. Lift the cube and move it toward the goal.
5. Lower and release the cube.


## Model architecture
- Action Chunking Transformer : resnet18 + transformer, predicting 20 future actions per observation.

```mermaid
flowchart TD
    A["robot state (B, 12)"] --> C
    B["image (B, 3, 224, 224)"] --> D

    C["state encoder: MLP (B, 256)"] --> E
    D["vision encoder: resnet18 (B, 512)"] --> F
    F["visual proj: Linear (B, 256)"] --> G

    E["+ state modality embedding (B, 256)"]
    G["+ vision modality embedding (B, 256)"]

    E --> H
    G --> H

    H["memory (B, 2, 256)"] --> J
    I["learnable action queries (B, 20, 256)"] --> J

    J["transformer decoder x 3 (B, 20, 256)"]

    J --> K["Position Head (B, 20, 3)"]
    J --> L["Gripper Head (B, 20, 1)"]

    K --> M["20 future position displacements (dx, dy, dz)"]
    L --> N["20 future open / close logits"]
```

## evaluation #1 closed-loop
- Success Rate: 40%
- Mean Final XY Error: 10.1 cm