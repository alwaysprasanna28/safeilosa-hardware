#!/usr/bin/env python
import sys
import select
import termios
import tty
import time

import rospy
from geometry_msgs.msg import Vector3


def _get_key(timeout):
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
    if rlist:
        return sys.stdin.read(1)
    return None


def main():
    rospy.init_node("keyboard_teleop", anonymous=True)
    topic = rospy.get_param("~topic", "/spacenav/offset")
    scale = float(rospy.get_param("~scale", 0.5))
    hold_time = float(rospy.get_param("~hold_time", 0.2))
    rate_hz = float(rospy.get_param("~rate", 20.0))

    pub = rospy.Publisher(topic, Vector3, queue_size=1)
    rate = rospy.Rate(rate_hz)

    msg = Vector3()
    last_key_time = 0.0

    print("Keyboard teleop -> %s" % topic)
    print("Use WASD for x/y, R/F for z, space to zero, q to quit")
    print("scale=%.3f hold_time=%.3f rate=%.1f" % (scale, hold_time, rate_hz))

    old_attrs = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        while not rospy.is_shutdown():
            key = _get_key(timeout=0.01)
            if key:
                last_key_time = time.time()
                if key == "w":
                    msg.x = scale
                elif key == "s":
                    msg.x = -scale
                elif key == "a":
                    msg.y = scale
                elif key == "d":
                    msg.y = -scale
                elif key == "r":
                    msg.z = scale*0.2
                elif key == "f":
                    msg.z = -scale*0.2
                elif key == " ":
                    msg.x = msg.y = msg.z = 0.0
                elif key == "q":
                    break

            if time.time() - last_key_time > hold_time:
                msg.x = msg.y = msg.z = 0.0

            pub.publish(msg)
            rate.sleep()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_attrs)


if __name__ == "__main__":
    main()
