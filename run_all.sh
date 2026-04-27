#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    echo ""
    echo "[run_all] Ctrl+C received — stopping car and shutting down..."

    # Stop path follower first so it stops publishing drive commands
    if [ -n "$PATH_PID" ]; then
        kill "$PATH_PID" 2>/dev/null || true
        wait "$PATH_PID" 2>/dev/null || true
    fi

    if [ -n "$DETECT_PID" ]; then
        kill "$DETECT_PID" 2>/dev/null || true
        wait "$DETECT_PID" 2>/dev/null || true
    fi

    # Signal driver to stop — its signal handler sends throttle=0, steer=0 over CAN
    if [ -n "$DRIVER_PID" ]; then
        kill "$DRIVER_PID" 2>/dev/null || true
        wait "$DRIVER_PID" 2>/dev/null || true
    fi

    if [ -n "$VIZ_PID" ]; then
        kill "$VIZ_PID" 2>/dev/null || true
        wait "$VIZ_PID" 2>/dev/null || true
    fi

    # Kill sensor processes
    for PID in "$ZED_PID" "$LIDAR_PID" "$JOY_PID"; do
        [ -n "$PID" ] && kill "$PID" 2>/dev/null || true
    done

    # Clean up any stray ros2 launch children
    pkill -f "zed_camera.launch.py" 2>/dev/null || true
    pkill -f "sllidar_s2_launch.py"  2>/dev/null || true
    pkill -f "joy_node"              2>/dev/null || true

    echo "[run_all] All processes stopped."
    exit 0
}

trap cleanup INT TERM

echo "[run_all] Starting sensors..."
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i &
ZED_PID=$!

ros2 launch sllidar_ros2 sllidar_s2_launch.py &
LIDAR_PID=$!

ros2 run joy joy_node --ros-args -p autorepeat_rate:=0.0 &
JOY_PID=$!

ros2 launch foxglove_bridge foxglove_bridge_launch.xml &
VIZ_PID=$!

echo "[run_all] Waiting 5 s for sensors to initialise..."
sleep 5

echo "[run_all] Starting driver..."
python3 "$SCRIPT_DIR/driver.py" &
DRIVER_PID=$!
sleep 1

echo "[run_all] Starting path follower..."
python3 "$SCRIPT_DIR/path_following.py" --loop &
PATH_PID=$!

echo "[run_all] Starting object detection..."
python3 "$SCRIPT_DIR/object_detection.py" &
DETECT_PID=$!

echo "[run_all] All processes running. Press Ctrl+C to stop safely."
wait
