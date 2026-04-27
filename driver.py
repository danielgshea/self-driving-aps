
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int64, Bool
import struct
import can
import threading
import time
import socket
import logging
import signal

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] [%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

throttle = 0
steer = 0

# Autonomy inputs
autonomy_enabled = True
shutdown_requested = False
auto_throttle = 0
auto_steer = 0

# Callback counters for logging
ps_throttle_callback_count = 0
ps_steer_callback_count = 0
xbox_throttle_callback_count = 0
xbox_steer_callback_count = 0

###
### Callbacks
###
def ps_throttle_callback(data):
    global auto_throttle, ps_throttle_callback_count
    auto_throttle = data.data
    ps_throttle_callback_count += 1
    if ps_throttle_callback_count <= 5:
        logger.info(f"[PS_THROTTLE CALLBACK #{ps_throttle_callback_count}] Received auto_throttle={auto_throttle}")
    elif ps_throttle_callback_count == 6:
        logger.info(f"[PS_THROTTLE] Callback working (received {ps_throttle_callback_count} messages, suppressing further logs)")

def ps_steer_callback(data):
    global auto_steer, ps_steer_callback_count
    auto_steer = data.data
    ps_steer_callback_count += 1
    if ps_steer_callback_count <= 5:
        logger.info(f"[PS_STEER CALLBACK #{ps_steer_callback_count}] Received auto_steer={auto_steer}")
    elif ps_steer_callback_count == 6:
        logger.info(f"[PS_STEER] Callback working (received {ps_steer_callback_count} messages, suppressing further logs)")

def xbox_throttle_callback(data):
    global throttle, xbox_throttle_callback_count
    throttle = data.data
    xbox_throttle_callback_count += 1
    if xbox_throttle_callback_count <= 5:
        logger.info(f"[XBOX_THROTTLE CALLBACK #{xbox_throttle_callback_count}] Received throttle={throttle}")

def xbox_steer_callback(data):
    global steer, xbox_steer_callback_count
    steer = data.data
    xbox_steer_callback_count += 1
    if xbox_steer_callback_count <= 5:
        logger.info(f"[XBOX_STEER CALLBACK #{xbox_steer_callback_count}] Received steer={steer}")



def _signal_handler(sig, frame):
    global shutdown_requested
    shutdown_requested = True


def main(args=None):
    global throttle, steer, shutdown_requested
    
    # Initialize CAN bus with proper socket configuration
    bus = None
    max_retries = 5
    retry_count = 0
    
    while bus is None and retry_count < max_retries:
        try:
            bus = can.interface.Bus(
                bustype='socketcan', 
                channel='can0', 
                bitrate=250000,
                receive_own_messages=False,
                can_filters=None
            )
            
            # Increase socket buffer sizes to prevent "No buffer space available" errors
            if hasattr(bus, 'socket') and bus.socket:
                try:
                    # Grow buffers up to system maximum (may require root)
                    bus.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
                    bus.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                    logger.info("Set CAN socket send/receive buffer sizes to 4MB")
                except Exception as e:
                    logger.warning(f"Could not set socket buffer sizes: {e}")
                try:
                    # Report actual values
                    snd = bus.socket.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
                    rcv = bus.socket.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                    logger.info(f"CAN socket buffers: SO_SNDBUF={snd} SO_RCVBUF={rcv}")
                except Exception:
                    pass

            signal.signal(signal.SIGINT, _signal_handler)
            signal.signal(signal.SIGTERM, _signal_handler)
            logger.info("CAN bus initialized successfully")
        except Exception as e:
            retry_count += 1
            logger.error(f"Failed to initialize CAN bus (attempt {retry_count}/{max_retries}): {e}")
            if retry_count < max_retries:
                time.sleep(1)
            else:
                logger.error("Could not initialize CAN bus after retries. Exiting.")
                return
    
    rclpy.init(args=args)
    node = Node("driver")

    logger.info("="*60)
    logger.info("Driver Node Starting")
    logger.info("  Subscribing to Pure Pursuit topics:")
    logger.info("    - /ps_throttle")
    logger.info("    - /ps_steer")
    logger.info("  Subscribing to Xbox topics:")
    logger.info("    - /xbox_throttle")
    logger.info("    - /xbox_steer")
    logger.info(f"  Autonomy enabled: {autonomy_enabled}")
    logger.info("="*60)

    # Subscript to pure pursuit channels
    node.create_subscription(Int64, "/ps_throttle", ps_throttle_callback, 5)
    node.create_subscription(Int64, "/ps_steer", ps_steer_callback, 5)

    # Subscribe to xbox channels
    node.create_subscription(Int64, "/xbox_throttle", xbox_throttle_callback, 5)
    node.create_subscription(Int64, "/xbox_steer", xbox_steer_callback, 5)

    thread = threading.Thread(target=rclpy.spin, args=(node, ), daemon=True)
    thread.start()
 
    rate = node.create_rate(20, node.get_clock())
    error_count = 0
    loop_count = 0
    last_log_time = time.time()
    
    while rclpy.ok() and not shutdown_requested:
        try:
            loop_count += 1
            
            # Choose which inputs to send based on autonomy flag
            if autonomy_enabled:
                send_throttle = int(auto_throttle)
                send_steer = int(auto_steer)
            else:
                send_throttle = int(throttle)
                send_steer = int(steer)

            # Log periodically (every second)
            current_time = time.time()
            if current_time - last_log_time >= 1.0:
                logger.info(f"[DRIVER LOOP] Iteration {loop_count}: "
                           f"throttle={throttle}, steer={steer}, "
                           f"sending throttle={send_throttle}, steer={send_steer}, "
                           f"autonomy={autonomy_enabled}")
                last_log_time = current_time
            
            # Log first few iterations
            if loop_count <= 5:
                logger.info(f"[DRIVER SEND #{loop_count}] Sending CAN: throttle={send_throttle}, steer={send_steer}")

            # DO NOT COMPUTE THE PWM VALUES IN ORIN. Just send the raw command values. 
            can_data = struct.pack('>hhI', send_throttle, send_steer, 0)

            # Create a CAN message with can_data and arbitration_id 0x1, and send it.
            can_msg = can.Message(arbitration_id=0x1, data=can_data, is_extended_id=False)
            bus.send(can_msg, timeout=1.0)
            error_count = 0  # Reset error count on success

        except can.CanError as error:
            error_count += 1
            msg = str(error)
            if "No buffer space available" in msg or "ENOBUFS" in msg:
                logger.error(f"CAN buffer full (attempt {error_count}): {msg}")
                # Dump CAN state once when errors start
                if error_count == 1:
                    try:
                        import subprocess
                        can_info = subprocess.check_output(["ip", "-details", "link", "show", "can0"]).decode().strip()
                        logger.info(f"CAN interface status:\n{can_info}")
                    except Exception:
                        pass
                # Back off for a bit before retrying
                time.sleep(0.05 * error_count)
            else:
                if error_count <= 5:
                    logger.error(f"CAN error (attempt {error_count}): {msg}")

            # If errors persist, attempt a bus reset (may require sudo)
            if error_count >= 10:
                logger.error("Persistent CAN errors detected. Please reset the CAN interface (requires root):")
                logger.error("  sudo ip link set can0 down && sudo ip link set can0 up")
                error_count = 0

        except Exception as error:
            error_count += 1
            if error_count <= 5:
                logger.error(f"An unexpected exception occurred: {type(error).__name__}: {error}")

        finally:
            rate.sleep()

    # Send a zero command so the car stops when this node exits
    if bus is not None:
        try:
            stop_data = struct.pack('>hhI', 0, 0, 0)
            stop_msg = can.Message(arbitration_id=0x1, data=stop_data, is_extended_id=False)
            bus.send(stop_msg, timeout=1.0)
            logger.info("Sent stop command (throttle=0, steer=0) to CAN bus")
            bus.shutdown()
        except Exception as e:
            logger.error(f"Failed to send stop command: {e}")

    rclpy.shutdown()

	
if __name__ == '__main__':
	main()