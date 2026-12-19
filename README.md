# physical_ai_projects
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-76B900?style=flat-square&logo=nvidia&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-22314E?style=flat-square&logo=ros&logoColor=white)

## Overview
This project covers the basics of controlling Franka panda robot and imitation learning in Isaac sim.

## Project structure
```text
|   .gitignore
|   README.md
+---01_franka_basics
|       01_read_joint.py
|       02_move_joint.py
|       03_move_cartesian_01.py
|       04_move_cartesian_02.py
|
+---02_ros2
|   |   05_pick_and_place.py
|   |   06_ros2_publish.py
|   |   07_ros2_command.py
|   |
|   \---08_tasks
|           grasp_calibration.py
|           pick_place.py
|           precise_placement.py
|
+---03_behavior_cloning
|   +---09_teleoperation
|   |       gui_teleop.py
|   |       keyboard_control.py
|   |       README.md
|   |
|   +---10_recoder
|   |       keyboard_control.py
|   |       README.md
|   |       record_demonstrations.py
|   |
|   \---11_behavior_cloning
|           check_dataset.py
|           dataset.py
|           evaluate.py
|           model.py
|           train.py
|           train_log.txt
|
+---04_vision_behavior_cloning
|   |   dataset.py
|   |   evaluate.py
|   |   evaluate_vbc_offline.py
|   |   evaluate_vision_12d.log
|   |   finetune_place.py
|   |   finetune_place_v2.py
|   |   place_action_analysis.png
|   |   place_action_loss_v2.png
|   |   plot_place_actions.py
|   |   record_demonstration.py
|   |   train.py
|   |   train_12d_new.log
|   |   train_12d_zweighted.log
|   |   train_loss_v2.log
|   |   vbc_model.py
|   |   z_action_analysis_12d.log
|   |   z_action_comparison_12d.csv
|   |   z_action_comparison_zweighted.csv
|   \---z_action_comparison_zweighted.csv
|
+---04_vision_behavior_cloning_auto
|   |   evaluate_auto_12d.py
|   |   generate_expert_demos.py
|   |   offline_test_12d.py
|   |   README.md
|   |   train.log
|   |   train_auto_12d.py
|   |   validate_auto_demos.py
|   \---vbc_model.py
|
+---05_action_chunking
|   |   act_dataset.py
|   |   act_eval_results.csv
|   |   act_model.py
|   |   evaluate_act.py
|   |   README.md
|   \---train_act.py
|
\---06_vision_language_action
        generate_vla_demos.py
```


## GPU setting
Remote GPU from Runpod (RTX5090)
- task 01 ~ 03 : Issac sim 4.0. Since runpod only offers TCP, viewing the remote server screen was impossible because Issac streaming service requires UDP.
- task 04 ~ : Issac sim 6.1.0 (found another runpod template)
<details>
<summary><strong>Server setting for Issac sim 4.0</strong></summary>

### Setting up Issac sim on Runpod
1. Create runpod server with the template beloew
   - From: https://github.com/Sa3d-99/runpod_noVNC_isaac_sim
2. Change the template container start command into
```
{
  "entrypoint": ["bash", "-c"],
  "cmd": ["curl -fsSL https://raw.githubusercontent.com/Sa3d-99/runpod_noVNC_isaac_sim/main/bootstrap.sh | bash; sleep infinity"]
}
```
3. HTTP service (wait a bit .. )
4. Access the server with SSH (not "SSH exposed to TCP")
5. If you accidently exit the simulator in the server then, ```./isaac-sim.sh --allow-root```
6. vscode + SSH setting
   - control the server with your local machine through vscode
### vscode + SSH
1. install remote SSH extension
2. public key of mine
```
# Windows
Get-Content ~\.ssh\id_ed25519.pub

# mac
cat ~/.ssh/id_ed25519.pub
```
3. code
```bash
apt update
apt install -y openssh-server
mkdir -p /run/sshd
/usr/run.sshd or /usr/sbin/sshd

mkdir -p ~/.ssh
chmod 700 ~/.ssh
echo 'YOUR_PUBLIC_KEY' >> ~/.ssh/authorized_keys
# type your public key
chmod 600 ~/.ssh/authorized_keys
```
4. vscode config
```
remote-SSH config file

Host runpod
    HostName {HOST_IP}
    User root
    Port {PORT}
    IdentityFile ~/.ssh/id_ed25519
    
ssh runpod # through terminal
Remote-SSH -> Connect to Host -> runpod # through vscode
```
7. Connect it to git to manage the repository
### Git SSH
public key
- generate a private/public key on the remote server
```
ssh-keygen -t ed25519 -C "{github_email}"
cat ~/.ssh/id_ed25519.pub
```
- add this public key on github
- ssh -T git@github.com

## ROS2 humble installation
- Ubuntu 22.04 Jammy
- Isaac Sim 4.0
- ROS 2 Humble + Ubuntu 22.04 based on NVIDIA doc
```
apt update
apt install -y locales software-properties-common curl

locale-gen en_US en_US.UTF-8
update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

add-apt-repository universe

apt update
apt install -y curl

curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  > /etc/apt/sources.list.d/ros2.list

# ROS humble
apt update
apt upgrade -y

apt install -y ros-humble-desktop
apt install -y \
    python3-colcon-common-extensions \
    python3-rosdep \
    build-essential

source /opt/ros/humble/setup.bash
ros2 --help
printenv ROS_DISTRO

mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
ros2 pkg create robot_control --build-type ament_python --dependencies rclpy sensor_msgs

# colcon install
apt update
apt install -y python3-colcon-common-extensions
colcon --help

# ROS workspace
source /opt/ros/humble/setup.bash
cd ~/ros2_ws
source install/setup.bash
```
</details>

<details>
<summary><strong>Server settung for Isaac sim 6.1.0</strong></summary>

### Setting up Issac sim on Runpod
1. run a pod with the template: isaac-sim-6.1.0
2. enter server
3. vscode connection
  ```bash
  mkdir -p ~/.ssh
  chmod 700 ~/.ssh
  echo 'YOUR_PUBLIC_KEY' >> ~/.ssh/authorized_keys
  chmod 600 ~/.ssh/authorized_keys

  # change the config of remote-ssh on your local vscode

  ssh runpod # on your local machine terminal
  ```
4. (optinal) connect to Git
5. activate the conda virtual env
  ```bash 
  source /opt/conda/etc/profile.d/conda.sh
  conda activate env_isaacsim
  # set the display
  export DISPLAY=:1
  # execute
  python {task}.py
  ```
### Troubleshooting
#### #1 : TorchVision Import Error

After restarting the RunPod environment, the Isaac Sim script terminated during the `torchvision` import.

**Environment**
- PyTorch: `2.11.0+cu128`
- TorchVision: `0.26.0`
- TorchAudio: `2.11.0`
- Python: `3.12`

**Cause**

The TorchVision C++ operators were not properly registered, likely due to an incompatible or incorrectly installed binary.

**Fix**

Reinstall TorchVision using the CUDA 12.8 wheel index without modifying PyTorch:

```bash
python -m pip uninstall -y torchvision
python -m pip install --no-deps --no-cache-dir torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```


#### #2: ROS 2 keyboard controller

**Problem**
`ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'`

**Cause:**
Python version mismatch:
- Isaac Sim Conda environment: Python 3.12
- ROS 2 Humble: Python 3.10

**Solution:**
Run the keyboard controller using system Python 3.10 instead of Conda Python.

Terminal 1 — Isaac Sim Recorder
```bash
conda activate env_isaacsim
cd ~/Desktop/physical_ai_projects/project04_vbc
DISPLAY=:1 OMNI_KIT_ALLOW_ROOT=1 python record_demonstration.py
```

Terminal 2 — ROS 2 Keyboard Controller
```bash
conda deactivate
source /opt/ros/humble/setup.bash
cd ~/Desktop/physical_ai_projects/project03_bcmodel/10_recoder
/usr/bin/python3 keyboard_control.py
```
</details>
