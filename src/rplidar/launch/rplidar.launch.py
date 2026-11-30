import os
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():

    pkg = os.path.join(get_package_share_directory('rplidar'))
    xacro_file = os.path.join(pkg, 'urdf', 'lidar.urdf.xacro') 
    doc = xacro.process_file(xacro_file)
    robot_description = {'robot_description': doc.toxml()}

    node_robot_state_publisher = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[robot_description, {'use_sim_time': True}]
        )

    rplidar_node = Node(
            package='rplidar_ros',
            executable='rplidar_composition',
            output='screen',
            parameters=[{
                'serial_port': '/dev/ttyUSB0',
                'frame_id': 'lidar',
                'angle_compensate': True,
                'scan_mode': 'Standard'
            }]
        )

    return LaunchDescription([
        node_robot_state_publisher,
        rplidar_node
    ])
