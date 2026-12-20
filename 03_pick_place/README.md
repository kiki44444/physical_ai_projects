## 01_pick_and_place_cube_position
- the simplest pick and place task
- move the position of cube

## 02_pick_and_place_cube_pose
- move the position + orientation(pose) of cube

### trouble shooting: offset issue
The RMPFlow target position, actual gripper center, and cube center do not necessarily coincide. Instead of using a hardcoded placement height, the system measures two offsets: (a) and (b)
![offset_image](../images/01_readme_image.jpeg)
## 03_pick_and_place_cuboid_pose
- move the position + orientation(pose) of cuboid

* block vs cube
    - block: rectangular planes ex) 10 x 4 x 2 cm
    - cube: ex) 3 x 3 x 3 cm