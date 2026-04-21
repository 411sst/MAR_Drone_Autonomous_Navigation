#!/usr/bin/env python3
"""
fake_drone_node.py — Simulates a drone for RViz2 visualization.

This single node does everything:
  - Broadcasts TF: map -> odom -> base_link
  - Publishes /odom (nav_msgs/Odometry)
  - Publishes /scan (sensor_msgs/LaserScan) from a hardcoded indoor map
  - Subscribes to /cmd_vel to move the drone
  - Publishes the map as /map (nav_msgs/OccupancyGrid)

No Gazebo, no physics engine — just pure ROS2 + RViz2.
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry, OccupancyGrid, MapMetaData
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster


class FakeDroneNode(Node):
    def __init__(self):
        super().__init__('fake_drone')

        # Drone state
        self.x = 2.0
        self.y = 5.0
        self.z = 1.0   # altitude (for display only)
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0

        # Indoor map: 10m x 10m, 0.05m resolution = 200x200 grid
        self.map_resolution = 0.05
        self.map_width = 200
        self.map_height = 200
        self.map_origin_x = 0.0
        self.map_origin_y = 0.0
        self.walls = self._build_walls()
        self.map_data = self._generate_map()

        # TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)

        # Publishers
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # Map uses transient local QoS (like map_server)
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', map_qos)

        # Subscriber
        self.cmd_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_cb, 10)

        # Timers
        self.create_timer(0.02, self.update_loop)      # 50Hz physics
        self.create_timer(0.1, self.publish_scan)       # 10Hz lidar
        self.create_timer(2.0, self.publish_map)        # Publish map periodically

        # Publish map immediately
        self.publish_map()

        self.get_logger().info(
            f'Fake drone started at ({self.x:.1f}, {self.y:.1f}). '
            f'Visualize in RViz2!')

    # ─── INDOOR MAP DEFINITION ───────────────────────────────────

    def _build_walls(self):
        """Define wall segments as (x1,y1,x2,y2) lines."""
        walls = []
        t = 0.08  # wall thickness (half)

        # Outer walls
        walls += self._rect_walls(0, 0, 10, 10, t)

        # Interior wall 1: x=4, y=0..4 (below door)
        walls.append((4-t, 0, 4+t, 4.0))
        # Interior wall 1: x=4, y=5.5..10 (above door)
        walls.append((4-t, 5.5, 4+t, 10.0))

        # Interior wall 2: x=7, y=0..6 (below door)
        walls.append((7-t, 0, 7+t, 6.0))
        # Interior wall 2: x=7, y=7.5..10 (above door)
        walls.append((7-t, 7.5, 7+t, 10.0))

        # Table in left room
        walls.append((1.4, 2.2, 2.6, 2.8))

        # Shelf in right room
        walls.append((8.3, 2.25, 8.7, 3.75))

        # Box in corridor
        walls.append((5.2, 4.7, 5.8, 5.3))

        # Pillar in corridor (approximated as small square)
        walls.append((5.3, 7.8, 5.7, 8.2))

        return walls

    def _rect_walls(self, x1, y1, x2, y2, t):
        """Generate 4 wall rects for a room boundary."""
        return [
            (x1, y1, x2, y1+t),       # bottom
            (x1, y2-t, x2, y2),       # top
            (x1, y1, x1+t, y2),       # left
            (x2-t, y1, x2, y2),       # right
        ]

    def _generate_map(self):
        """Generate occupancy grid from wall definitions."""
        grid = np.zeros((self.map_height, self.map_width), dtype=np.int8)
        # -1 = unknown, 0 = free, 100 = occupied

        for wx1, wy1, wx2, wy2 in self.walls:
            # Convert world coords to grid coords
            gx1 = max(0, int((wx1 - self.map_origin_x) / self.map_resolution))
            gy1 = max(0, int((wy1 - self.map_origin_y) / self.map_resolution))
            gx2 = min(self.map_width, int((wx2 - self.map_origin_x) / self.map_resolution))
            gy2 = min(self.map_height, int((wy2 - self.map_origin_y) / self.map_resolution))
            grid[gy1:gy2, gx1:gx2] = 100

        return grid

    def _point_in_wall(self, px, py):
        """Check if a point is inside any wall."""
        for wx1, wy1, wx2, wy2 in self.walls:
            if wx1 <= px <= wx2 and wy1 <= py <= wy2:
                return True
        return False

    # ─── SIMULATED LIDAR ─────────────────────────────────────────

    def _raycast(self, ox, oy, angle, max_range=12.0):
        """Cast a ray from (ox,oy) at angle, return distance to first wall."""
        step = 0.03  # 3cm steps
        dist = 0.15  # min range
        dx = math.cos(angle)
        dy = math.sin(angle)

        while dist < max_range:
            px = ox + dx * dist
            py = oy + dy * dist

            # Out of map bounds
            if px < 0 or px > 10 or py < 0 or py > 10:
                return dist

            if self._point_in_wall(px, py):
                return dist

            dist += step

        return max_range

    # ─── CALLBACKS ───────────────────────────────────────────────

    def cmd_vel_cb(self, msg):
        self.vx = msg.linear.x
        self.vy = msg.linear.y
        self.vyaw = msg.angular.z

    # ─── MAIN LOOP ───────────────────────────────────────────────

    def update_loop(self):
        dt = 0.02
        now = self.get_clock().now()

        # Update position (simple kinematics, body frame)
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)

        new_x = self.x + (self.vx * cos_y - self.vy * sin_y) * dt
        new_y = self.y + (self.vx * sin_y + self.vy * cos_y) * dt

        # Simple collision check — don't move into walls
        if not self._point_in_wall(new_x, new_y):
            self.x = new_x
            self.y = new_y

        self.yaw += self.vyaw * dt

        # Clamp to map bounds
        self.x = max(0.3, min(9.7, self.x))
        self.y = max(0.3, min(9.7, self.y))

        # ── Broadcast TF: map -> odom (identity) ──
        t_map_odom = TransformStamped()
        t_map_odom.header.stamp = now.to_msg()
        t_map_odom.header.frame_id = 'map'
        t_map_odom.child_frame_id = 'odom'
        t_map_odom.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t_map_odom)

        # ── Broadcast TF: odom -> base_link ──
        t_odom_base = TransformStamped()
        t_odom_base.header.stamp = now.to_msg()
        t_odom_base.header.frame_id = 'odom'
        t_odom_base.child_frame_id = 'base_link'
        t_odom_base.transform.translation.x = self.x
        t_odom_base.transform.translation.y = self.y
        t_odom_base.transform.translation.z = self.z
        # Yaw to quaternion
        t_odom_base.transform.rotation.z = math.sin(self.yaw / 2.0)
        t_odom_base.transform.rotation.w = math.cos(self.yaw / 2.0)
        self.tf_broadcaster.sendTransform(t_odom_base)

        # ── Publish Odometry ──
        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = self.z
        odom.pose.pose.orientation.z = math.sin(self.yaw / 2.0)
        odom.pose.pose.orientation.w = math.cos(self.yaw / 2.0)
        odom.twist.twist.linear.x = self.vx
        odom.twist.twist.linear.y = self.vy
        odom.twist.twist.angular.z = self.vyaw
        self.odom_pub.publish(odom)

    def publish_scan(self):
        """Publish simulated 360° laser scan."""
        now = self.get_clock().now()
        num_rays = 360
        angle_min = -math.pi
        angle_max = math.pi
        angle_inc = (angle_max - angle_min) / num_rays

        ranges = []
        for i in range(num_rays):
            angle = angle_min + i * angle_inc
            world_angle = self.yaw + angle
            dist = self._raycast(self.x, self.y, world_angle)
            ranges.append(dist)

        scan = LaserScan()
        scan.header.stamp = now.to_msg()
        scan.header.frame_id = 'lidar_link'
        scan.angle_min = angle_min
        scan.angle_max = angle_max
        scan.angle_increment = angle_inc
        scan.range_min = 0.15
        scan.range_max = 12.0
        scan.ranges = ranges
        scan.time_increment = 0.0
        scan.scan_time = 0.1
        self.scan_pub.publish(scan)

    def publish_map(self):
        """Publish the occupancy grid map."""
        now = self.get_clock().now()
        msg = OccupancyGrid()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'map'

        msg.info = MapMetaData()
        msg.info.resolution = self.map_resolution
        msg.info.width = self.map_width
        msg.info.height = self.map_height
        msg.info.origin.position.x = self.map_origin_x
        msg.info.origin.position.y = self.map_origin_y
        msg.info.origin.orientation.w = 1.0

        msg.data = self.map_data.flatten().tolist()
        self.map_pub.publish(msg)
        self.get_logger().info('Map published', once=True)


def main(args=None):
    rclpy.init(args=args)
    node = FakeDroneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
