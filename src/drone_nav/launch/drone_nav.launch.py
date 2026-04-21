"""
Autonomous Indoor Drone Navigation — RViz2 Only
Launches the fake drone simulator, robot model, and RViz2.

Usage:
  ros2 launch drone_nav drone_nav.launch.py

Then in another terminal:
  # Patrol all rooms:
  ros2 run drone_nav waypoint_nav.py --ros-args -p mode:=patrol

  # Or click "2D Goal Pose" in RViz toolbar:
  ros2 run drone_nav waypoint_nav.py

  # Or single goal:
  ros2 run drone_nav waypoint_nav.py --ros-args -p mode:=single -p goal_x:=8.5 -p goal_y:=7.0
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('drone_nav')
    urdf_file = os.path.join(pkg, 'urdf', 'quadrotor.urdf')
    rviz_config = os.path.join(pkg, 'config', 'drone_rviz.rviz')

    # Read URDF as string
    with open(urdf_file, 'r') as f:
        robot_desc = f.read()

    return LaunchDescription([

        # Robot State Publisher (publishes /robot_description + TF for joints)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_desc}],
            output='screen',
        ),

        # Joint State Publisher (for fixed joints)
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            output='screen',
        ),

        # Fake drone node (TF, odom, scan, map — all simulated)
        Node(
            package='drone_nav',
            executable='fake_drone_node.py',
            name='fake_drone',
            output='screen',
        ),

        # RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_config],
            output='screen',
        ),
    ])
