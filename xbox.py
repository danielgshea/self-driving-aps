
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Int64
import threading
import curses

stdscr = curses.initscr()

# Throttle should be bounded between [-20, +20]
MAX_MANUAL_THROTTLE_FORWARD = 28
MAX_MANUAL_THROTTLE_REVERSE = 57

# Steering should be bounded between [-100, +100]

steering = 0
throttle = 0
use_xbox = False # Default to not using xbox, only once 'A' is pressed should we use xbox controller
prev_a_button = 0

def joy_callback(data):
	global steering, throttle, use_xbox, prev_a_button
	print(data)
	a_button = data.buttons[0]
	if a_button == 1 and prev_a_button == 0:  # rising edge only
		use_xbox = not use_xbox
	prev_a_button = a_button

	steering = -1 * int(data.axes[2] * 100) # Right joystick horizontal axis
	if data.axes[1] < 0:
		throttle = int(data.axes[1] * MAX_MANUAL_THROTTLE_REVERSE)
	else:
		throttle = int(data.axes[1] * MAX_MANUAL_THROTTLE_FORWARD)



def main(args=None):
	global steering, throttle, use_xbox

	rclpy.init(args=args)
	node = Node("xbox_controller_node")

	# Subscribe to the 'joy' topic
	# Create publishers for the manual_throttle and manual_steering commands
	# Step 1 create subscription for joystick
	node.create_subscription(Joy, "joy", joy_callback, 5)

	# create publishers for steering and throttle
	steering_topic_name = "/xbox_steer"
	throttle_topic_name = "/xbox_throttle"
	steering_pub = node.create_publisher(Int64, steering_topic_name, 10)
	throttle_pub = node.create_publisher(Int64, throttle_topic_name, 10)


	thread = threading.Thread(target=rclpy.spin, args=(node, ), daemon=True)
	thread.start()

	rate = node.create_rate(20, node.get_clock())
        
	while rclpy.ok():

		try:

			# convert these values to Int64
			steering_msg = Int64()
			steering_msg.data = steering
			throttle_msg = Int64()
			throttle_msg.data = throttle

			# publish the data
			# steering_pub.publish(steering_msg)
			if use_xbox:
				throttle_pub.publish(throttle_msg)
				steering_pub.publish(steering_msg)

			# stdscr.refresh()
			# stdscr.addstr(1, 25, 'Xbox Controller       ')
			# stdscr.addstr(2, 25, 'Throttle: %.2f  ' % throttle)
			# stdscr.addstr(3, 25, 'Steering: %.2f  ' % steering)
			# stdscr.addstr(4, 25, f'Using xbox is {use_xbox}')

			rate.sleep()
		except KeyboardInterrupt:
			curses.endwin()
			print("Ctrl+C captured, ending...")
			break
	
	rclpy.shutdown()

if __name__ == '__main__':
	main()
