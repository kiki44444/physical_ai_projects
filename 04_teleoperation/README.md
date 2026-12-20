# Franka Teleoperation (Isaac Sim 4.0 + ROS 2 Humble)

Two-terminal setup.

## Terminal 1: Isaac Sim GUI

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate env_isaacsim

cd physical_ai_projects/04_teleoperation
export DISPLAY:=1
DISPLAY=:1 python gui_teleop.py # or python gui_teleop.py
```

## Terminal 2: keyboard commands

```bash
cd /root/physical_ai_projects/04_teleoperation
python keyboard_control.py
```

Keep terminal 2 focused for key presses; watch the GUI in VNC.

W/S: X +/-; A/D: Y +/-; Q/E: Z +/-; O: open; C: close; X: quit keyboard controller.