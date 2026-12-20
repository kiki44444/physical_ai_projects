# Franka Teleoperation (Isaac Sim 4.0 + ROS 2 Humble)
Two-terminal setup + demonstration recording function

## Terminal 1: Isaac Sim GUI

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate env_isaacsim

cd /root/physical_ai_projects/05_demonstration
export DISPLAY:=1
DISPLAY=:1 python gui_teleop.py # or python gui_teleop.py
```

## Terminal 2: keyboard commands
```bash
source /opt/ros/humble/setup.bash
cd /root/Desktop/physical_ai_projects/05_demonstration
/usr/bin/python3 keyboard_control.py
```

Keep terminal 2 focused for key presses; watch the GUI in VNC.

W/S: X +/-; A/D: Y +/-; Q/E: Z +/-; O: open; C: close; X: quit keyboard controller; **R: record; P: save; N: reset**
        