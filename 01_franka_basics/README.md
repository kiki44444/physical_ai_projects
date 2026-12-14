## 01_read_joint
Read joint positions of Fanka panda

- units:
    - joint = radian
    - finger_joing = m
    
## 02_move_joint
Change the joint configuration

## 03_move_cartesian_01
Inverse kinetics solver to compute joint configurations to achieve the target position
- compute actions before starting the physical sim

## 04_move_cartesian_02
RMPFlow controller to generate actions toward the target position
- compute while the physical sim