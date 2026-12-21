# Vision policy for pick and place
## overview
franka panda pick and place task with vision conditioned policy

## Isaac sim version
isaac sim 6.1

## demonstration dataset
- observation:
  - visual obs: (224, 224, 3)
  - robot state and goal: 15 dim
    - joint_position : 9
    - ee_position : 3
- target: 4 dim
  - gripper movement (displacement): dx, dy, dz
  - gripper open/close
  
* Compared to MLP policy, I removed cube position and marker(goal), now that i have image info and goal is fixed.
  
## Task

1. Observe the robot and a cube at a randomized starting position.
2. Move the end effector toward the cube.
3. Descend and close the gripper.
4. Lift the cube and move it toward the goal.
5. Lower and release the cube.

## Model architecture
pretrained resnet18 + MLP, predicting a single action per observation.
```mermaid
flowchart TD
    A["robot state (B, 12)"] --> C
    B["image (B, 3, 224, 224)"] --> D

    C["vision encoder: resnet18 (B, 512)"] --> E
    D["state encoder: linear + ReLU (B, 12) (B, 64)"] --> E

    E["fusion network: MLP (B, 576) -> (B, 128)"]

    E --> F["Position Head (B, 128) -> (B, 3)"]
    E --> G["Gripper Head (B, 128) -> (B, 1)"]

    F --> H["dx, dy, dz"]
    G --> I["Open / close logit"]
```

## training
- BATCH_SIZE = 32
- EPOCHS = 30
- LR = 1e-4
- optimizer: Adam

- Loss
  ```python
  target_delta_scaled = action_delta * 100.0
  position_loss = mse(predicted_delta_scaled, target_delta_scaled)
  gripper_loss = binary_cross_entropy_with_logits(gripper_logits, gripper_open)
  total_loss = position_loss + W * gripper_loss
  * W: gripper weight = 0.2
  ```

## evaluation #1 offline test
- Offline evaluation runs the policy on recorded expert observations and compares its predicted actions with the recorded expert actions.
- result
  ```
  device: cpu
  checkpoint: vision_policy_best.pt
  episodes: 4
  OVERALL OFFLINE EVALUATION
  Position MSE: 0.00000285
  Position MAE: 0.000976 m
  Gripper accuracy: 89.49%
  ```
## evaluation #2 closed-loop test
### Initial five episode

| Metric | Result |
| --- | ---: |
| Episodes | 5 |
| Gripper closed at least once | 3/5 |
| Cube lifted | 2/5 |
| Gripper reopened at least once | 3/5 |
| Successful stable placement | **1/5 (20%)** |
| Mean final cube-to-goal XY error | **0.142 m** |

| Episode | Outcome |
| --- | --- |
| 1 | Approached/descended, but gripper never closed; no lift |
| 2 | Grasped and lifted the cube, transported toward the goal, but did not finish placement within 40 s |
| 3 | Descended but did not close the gripper; no lift |
| 4 | Repeated gripper switching and cube displacement; no lift |
| 5 | **Successful pick, lift, transport, release, and stable placement** |

## Environment
- NVIDIA Isaac Sim **6.1.0**
- Franka Panda robot with RMPFlow motion control
- GPU experiments on an NVIDIA RTX 5090 (RunPod)
- Simulation physics step: approximately 1/60s
- Policy control frequency: 10Hz (one action every six physics steps)
- RGB camera images: 224 × 224 × 3
- The ResNet-18 backbone is frozen during training and kept in evaluation mode
- Images use `ResNet18_Weights.DEFAULT.transforms()` for preprocessing
- The gripper output is interpreted through a sigmoid: probability ≥ 0.5 means*open; otherwise closed

### Reproducibility note

The expert generator used an initial RMPFlow target of approximately **`[0.50, 0.00, 0.20]`**, whereas the recorded evaluation log's first predicted target is around **`[0.50, 0.04, 0.24]`**. This suggests the evaluated script used a different initial controller target. **Confirm and align the expert and evaluator target initialization before making a controlled performance comparison.** The measured EE pose (around `[0.497, 0.086, 0.280]` in the log) is not interchangeable with either controller target.