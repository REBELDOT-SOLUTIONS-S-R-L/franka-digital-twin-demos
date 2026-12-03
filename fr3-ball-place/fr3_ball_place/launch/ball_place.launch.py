"""Detector + sequencer of the ball-place demo (on the robot PC, next to fr3twin start --cameras).

    ros2 launch fr3_ball_place ball_place.launch.py [allow_motion:=false]
    ros2 service call /ball_place/check std_srvs/srv/Trigger    # plan only
    ros2 service call /ball_place/run std_srvs/srv/Trigger      # plan and run
    ros2 service call /ball_place/stop std_srvs/srv/Trigger
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("allow_motion", default_value="false",
                              description="let ~/run use a commander that can move the robot (fr3twin start --live)"),
        Node(package="fr3_ball_place", executable="detector", name="ball_place_detector", output="screen"),
        Node(package="fr3_ball_place", executable="sequencer", name="ball_place", output="screen",
             parameters=[{"allow_motion": ParameterValue(LaunchConfiguration("allow_motion"), value_type=bool)}]),
    ])
