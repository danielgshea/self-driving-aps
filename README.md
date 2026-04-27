# Autonomous Path Following with Object Detection

Self-driving car that follows waypoints, avoids obstacles, and detects colored objects. Visualized in Foxglove.


## Project Description

The Wolfwagen...

- Follows a predefined path using GPS-free waypoints
- Avoids obstacles using LiDAR and camera
- Detects yellow, red, and blue objects
- Can be controlled manually with Xbox controller

### How It Works

#### Path Following (APF Algorithm)
The car uses an **Artificial Potential Field (APF)** algorithm. It combines three forces to decide where to steer:

1. **Goal pull** — always tries to reach the next waypoint
2. **LiDAR push** — avoids obstacles detected by laser scanner
3. **Camera push** — avoids objects seen by the camera

These forces add up to create the final steering direction. The car slows down automatically when obstacles are nearby.

**Visualization:** Colored arrows in Foxglove show the forces
- Blue = goal direction
- Red = LiDAR avoidance
- Magenta = camera avoidance  
- Green = final direction

#### Object Detection
Simple 3-step process:
1. Find colored blobs in camera image (HSV color filtering)
2. Use depth camera to get 3D position
3. Track objects over time to keep consistent IDs

## How to Run

### Start Everything
```bash
cd /home/wolfwagen/ros2_ws/src/project5-dgshea
./run_all.sh
```
Press **Ctrl+C** to stop safely.

### Manual Control
Press **A** on Xbox controller to switch modes.

### Expected Results

- Configure the parameters in `path_following.py` (or keep the defaults)
```py
WAYPOINTS_X   = [0.0, 3.0, 3.0, 0.0]
WAYPOINTS_Y   = [0.0, 0.0, 3.0, 3.0]
```
- Set obstacles (blue, red, or yellow bricks) in the way of the desired path
- The car should navigate to each waypoint while avoiding the obstacles