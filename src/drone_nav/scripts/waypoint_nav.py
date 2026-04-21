#!/usr/bin/env python3
"""
waypoint_nav.py — Simple autonomous navigation for the fake drone.

Subscribes to /goal_pose (from RViz "2D Goal Pose" button) or takes
command-line waypoints. Plans a path using A* on the occupancy grid
and publishes /cmd_vel to drive the drone along it.

Also supports patrol mode through predefined indoor waypoints.

Usage:
  # Click goals in RViz:
  ros2 run drone_nav waypoint_nav.py

  # Patrol mode:
  ros2 run drone_nav waypoint_nav.py --ros-args -p mode:=patrol

  # Single goal:
  ros2 run drone_nav waypoint_nav.py --ros-args -p mode:=single -p goal_x:=8.5 -p goal_y:=7.0
"""
import math
import heapq
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path


PATROL_WAYPOINTS = [
    (2.0, 2.5),
    (2.0, 8.0),
    (5.5, 4.8),
    (5.5, 2.0),
    (5.5, 8.5),
    (8.5, 7.0),
    (8.5, 2.0),
    (5.5, 5.0),
]


class WaypointNav(Node):
    def __init__(self):
        super().__init__('waypoint_nav')

        self.declare_parameter('mode', 'rviz')   # 'rviz', 'patrol', 'single'
        self.declare_parameter('goal_x', 5.0)
        self.declare_parameter('goal_y', 5.0)
        self.declare_parameter('speed', 0.5)
        self.declare_parameter('goal_tolerance', 0.3)

        self.mode = self.get_parameter('mode').value
        self.speed = self.get_parameter('speed').value
        self.goal_tol = self.get_parameter('goal_tolerance').value

        # State
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.got_odom = False
        self.map_data = None
        self.map_info = None
        self.current_path = []
        self.path_index = 0
        self.patrol_index = 0
        self.navigating = False

        # Subscribers
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_cb, 10)

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_cb, map_qos)

        self.goal_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_cb, 10)

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/plan', 10)

        # Control loop
        self.create_timer(0.05, self.control_loop)  # 20Hz

        self.get_logger().info(f'Waypoint nav started in "{self.mode}" mode')

        if self.mode == 'single':
            gx = self.get_parameter('goal_x').value
            gy = self.get_parameter('goal_y').value
            self.create_timer(2.0, lambda: self._start_goal(gx, gy),)

        elif self.mode == 'patrol':
            self.create_timer(2.0, self._next_patrol)

    # ─── CALLBACKS ───────────────────────────────────────────────

    def odom_cb(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.got_odom = True

    def map_cb(self, msg):
        self.map_info = msg.info
        self.map_data = np.array(msg.data, dtype=np.int8).reshape(
            (msg.info.height, msg.info.width))
        self.get_logger().info('Map received', once=True)

    def goal_cb(self, msg):
        gx = msg.pose.position.x
        gy = msg.pose.position.y
        self.get_logger().info(f'Goal received from RViz: ({gx:.1f}, {gy:.1f})')
        self._start_goal(gx, gy)

    # ─── PATH PLANNING (A*) ─────────────────────────────────────

    def _world_to_grid(self, wx, wy):
        gx = int((wx - self.map_info.origin.position.x) / self.map_info.resolution)
        gy = int((wy - self.map_info.origin.position.y) / self.map_info.resolution)
        return gx, gy

    def _grid_to_world(self, gx, gy):
        wx = gx * self.map_info.resolution + self.map_info.origin.position.x
        wy = gy * self.map_info.resolution + self.map_info.origin.position.y
        return wx, wy

    def _is_free(self, gx, gy, inflate=3):
        """Check if grid cell and neighbors are free (inflation)."""
        for dx in range(-inflate, inflate + 1):
            for dy in range(-inflate, inflate + 1):
                nx, ny = gx + dx, gy + dy
                if nx < 0 or nx >= self.map_info.width:
                    return False
                if ny < 0 or ny >= self.map_info.height:
                    return False
                if self.map_data[ny, nx] > 50:
                    return False
        return True

    def _plan_path(self, sx, sy, gx, gy):
        """A* path planning on the occupancy grid."""
        if self.map_data is None:
            return []

        start = self._world_to_grid(sx, sy)
        goal = self._world_to_grid(gx, gy)

        if not self._is_free(goal[0], goal[1]):
            self.get_logger().warn('Goal is inside or too close to a wall!')
            return []

        # A* search
        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        closed = set()

        # 8-connected neighbors
        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1)]

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    wx, wy = self._grid_to_world(current[0], current[1])
                    path.append((wx, wy))
                    current = came_from[current]
                path.reverse()

                # Simplify: take every Nth point
                step = max(1, len(path) // 50)
                simplified = path[::step]
                if path and simplified[-1] != path[-1]:
                    simplified.append(path[-1])

                return simplified

            if current in closed:
                continue
            closed.add(current)

            for dx, dy in neighbors:
                nx, ny = current[0] + dx, current[1] + dy
                neighbor = (nx, ny)

                if neighbor in closed:
                    continue
                if not self._is_free(nx, ny, inflate=2):
                    continue

                move_cost = 1.414 if (dx != 0 and dy != 0) else 1.0
                tentative_g = g_score[current] + move_cost

                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h = math.hypot(nx - goal[0], ny - goal[1])
                    heapq.heappush(open_set, (tentative_g + h, neighbor))

        self.get_logger().warn('No path found!')
        return []

    # ─── NAVIGATION ──────────────────────────────────────────────

    def _start_goal(self, gx, gy):
        if not self.got_odom or self.map_data is None:
            self.get_logger().warn('Waiting for odom and map...')
            return

        self.get_logger().info(
            f'Planning path: ({self.x:.1f},{self.y:.1f}) -> ({gx:.1f},{gy:.1f})')

        path = self._plan_path(self.x, self.y, gx, gy)

        if not path:
            self.get_logger().error('Failed to plan path!')
            return

        self.current_path = path
        self.path_index = 0
        self.navigating = True
        self._publish_path_viz()

        self.get_logger().info(f'Path found with {len(path)} waypoints. Navigating...')

    def _publish_path_viz(self):
        """Publish path for RViz visualization."""
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        for wx, wy in self.current_path:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = wx
            pose.pose.position.y = wy
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)

        self.path_pub.publish(msg)

    def _next_patrol(self):
        if self.navigating:
            return
        if self.patrol_index >= len(PATROL_WAYPOINTS):
            self.patrol_index = 0
            self.get_logger().info('=== Patrol loop complete ===')

        gx, gy = PATROL_WAYPOINTS[self.patrol_index]
        self.patrol_index += 1
        self.get_logger().info(
            f'Patrol waypoint {self.patrol_index}/{len(PATROL_WAYPOINTS)}')
        self._start_goal(gx, gy)

    def control_loop(self):
        if not self.navigating or not self.current_path:
            return

        # Current target waypoint
        if self.path_index >= len(self.current_path):
            # Goal reached
            self.navigating = False
            self.cmd_pub.publish(Twist())  # stop
            self.get_logger().info('Goal reached!')

            if self.mode == 'patrol':
                self.create_timer(1.5, self._next_patrol)
            return

        tx, ty = self.current_path[self.path_index]

        # Distance and angle to target
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        target_yaw = math.atan2(dy, dx)

        # Waypoint reached?
        if dist < self.goal_tol:
            self.path_index += 1
            return

        # Compute angular error
        yaw_err = target_yaw - self.yaw
        # Normalize to [-pi, pi]
        while yaw_err > math.pi:
            yaw_err -= 2 * math.pi
        while yaw_err < -math.pi:
            yaw_err += 2 * math.pi

        cmd = Twist()

        # If pointing wrong direction, rotate first
        if abs(yaw_err) > 0.3:
            cmd.angular.z = 1.5 * yaw_err
            cmd.angular.z = max(-1.0, min(1.0, cmd.angular.z))
            cmd.linear.x = 0.1  # crawl forward while turning
        else:
            cmd.linear.x = min(self.speed, dist)
            cmd.angular.z = 1.0 * yaw_err

        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = WaypointNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
