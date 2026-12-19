
# project #3: Behavior cloining model
```text
physical_ai_projects/
├── 09_teleoperation/          # Control Franka Panda via ROS 2
├── 10_recoder/                # Collect and save demonstrations
│   ├── keyboard_control.py
│   ├── record_demonstrations.py
│   └── demonstrations/       # Recorded episodes (.npz)
│
├── 11_behavior_cloning/       # Train and evaluate a BC policy
│   ├── dataset.py
│   ├── chekc_dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
│
└── README.md
```
### task 9. Teleoperation
Implemented keyboard based teleoperation of a Franka Panda robot using ROS 2 and Isaac Sim.
### task 10. Demonstration Data 
Collected robot demonstrations, including joint states, end-effector positions, object positions, and control actions.
### task 11. Behavior cloning
Implemented and trained an MLP behavior cloning policy using PyTorch, and evaluated it in Isaac Sim.
