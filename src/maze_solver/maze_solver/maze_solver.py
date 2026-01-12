from math import hypot
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

class MazeSolverNode(Node):
    """Consume optimized goals, drive there with Nav2, and monitor progress."""

    def __init__(self) -> None:
        super().__init__("maze_solver_node")
            
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._nav_goal_active = False

        self._map = None
        self._active_goal_handle = None
        self._exit_reached = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goal_pose = (0, 0)
        self.goal_dist = None
        self._free_threshold = 50  # max occupancy value still treated as free
        self._neighbor_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        self.goal_sub = self.create_subscription(
            PoseStamped,
            "/maze_solver/goal_pose",
            self.goal_callback,
            10,
        )

        self.goal_distance_sub = self.create_subscription(
            PoseStamped,
            "/referee/distance_left",
            self.goal_dist_callback,
            10,
        )
        
        self.map_sub = self.create_subscription(
            OccupancyGrid,
            "/map",
            self.map_callback,
            1,
        )

        self.timer = self.create_timer(0.5, self.timer_callback)

    def map_callback(self, msg):
        self._map = msg

    def goal_callback(self, msg):
        self.goal_pose = msg
        
    def goal_dist_callback(self, msg):
        if hasattr(msg, "data"):
            try:
                self.goal_dist = float(msg.data)
                return
            except (TypeError, ValueError):
                pass
        self.goal_dist = msg
        
    def timer_callback(self) -> None:
        if self._exit_reached:
            return
        
        if self._map is None:
            self.get_logger().debug("Waiting for map data before planning frontiers...")
            return
        
        distance_left = self.goal_dist
        if distance_left is not None and distance_left <= 0.1:
            self._exit_reached = True
            self.get_logger().info("Exit reached; cancelling outstanding goals and stopping.")
            self._cancel_active_goal()
            return
        
        robot_xy = self._get_robot_xy()
        if robot_xy is None:
            self.get_logger().debug("Waiting for robot pose before planning frontiers...")
            return

        if self._nav_goal_active:
            return

        frontiers = self.build_frontiers()
        if not frontiers:
            self.get_logger().warning("No frontier candidates available; standing by.")
            return

        selected = self.select_frontier(frontiers, robot_xy, distance_left)
        if selected is None:
            self.get_logger().warning("Frontier scoring produced no viable target; standing by.")
            return

        target_pose = self._build_step_pose(robot_xy, selected)
        if target_pose is None:
            self.get_logger().warning("Failed to synthesize intermediate goal toward frontier.")
            return

        self._send_nav_goal(target_pose, "frontier")

    def _send_nav_goal(self, pose: PoseStamped, label: str) -> None:
        if not self.nav_client.server_is_ready():
            self.get_logger().info("Waiting for Nav2 action server to become ready...")
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose

        send_goal_future = self.nav_client.send_goal_async(
            goal_msg, feedback_callback=self._nav_feedback_callback
        )
        send_goal_future.add_done_callback(self._nav_goal_response_callback)
        self._nav_goal_active = True
        self._last_goal_position = (
            pose.pose.position.x,
            pose.pose.position.y,
        )
        self.get_logger().info(
            "Sent Nav2 %s goal toward (%.2f, %.2f)."
            % (label, self._last_goal_position[0], self._last_goal_position[1])
        )

    def _nav_goal_response_callback(self, future) -> None:
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().warning("Nav2 goal rejected; will retry when a fresh estimate arrives.")
            self._nav_goal_active = False
            return

        self.get_logger().info("Nav2 goal accepted; awaiting result...")
        self._active_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._nav_result_callback)

    def _nav_result_callback(self, future) -> None:
        result = future.result()
        status = getattr(result, "status", "unknown")
        self.get_logger().info(f"Nav2 goal finished with status: {status}")
        self._nav_goal_active = False
        self._active_goal_handle = None

    def _nav_feedback_callback(self, feedback_msg) -> None:
        feedback = feedback_msg.feedback if feedback_msg is not None else None
        if feedback and hasattr(feedback, "distance_remaining"):
            self.get_logger().debug(
                f"Nav2 goal distance remaining: {feedback.distance_remaining:.2f} m"
            )

    def _is_within_map(self, x: float, y: float) -> bool:
        if self._map is None:
            return True

        origin = self._map.info.origin.position
        res = self._map.info.resolution
        width = self._map.info.width
        height = self._map.info.height
        if width == 0 or height == 0:
            return False
        margin = res * 0.5
        x_min = origin.x + margin
        y_min = origin.y + margin
        x_max = origin.x + width * res - margin
        y_max = origin.y + height * res - margin
        return x_min <= x < x_max and y_min <= y < y_max

    def build_frontiers(self):
        if self._map is None or not self._map.data:
            return []

        width = self._map.info.width
        height = self._map.info.height
        data = self._map.data
        frontiers: set[tuple[int, int]] = set()
        for row in range(height):
            for col in range(width):
                idx = row * width + col
                value = self._normalize_cell_value(data[idx])
                if value == -1 or value > self._free_threshold:
                    continue

                for d_row, d_col in self._neighbor_offsets:
                    n_row = row + d_row
                    n_col = col + d_col
                    if (
                        n_row < 0
                        or n_row >= height
                        or n_col < 0
                        or n_col >= width
                    ):
                        continue
                    n_idx = n_row * width + n_col
                    neighbor_value = self._normalize_cell_value(data[n_idx])
                    if neighbor_value == -1:
                        frontiers.add((row, col))
                        break

        return list(frontiers)

    @staticmethod
    def _normalize_cell_value(value: int) -> int:
        if value == 255:
            return -1
        return value

    def select_frontier(self, frontiers, robot_xy, distance_to_exit_now=None):
        if not frontiers or self._map is None:
            return None

        exit_weight = 10.0  # heavily prioritize progress toward the exit
        robot_weight = 1.0
        res = self._map.info.resolution
        origin = self._map.info.origin.position

        goal_xy = None
        if isinstance(self.goal_pose, PoseStamped):
            goal_xy = (
                self.goal_pose.pose.position.x,
                self.goal_pose.pose.position.y,
            )
        elif isinstance(self.goal_pose, tuple) and len(self.goal_pose) >= 2:
            goal_xy = (float(self.goal_pose[0]), float(self.goal_pose[1]))

        if distance_to_exit_now is None:
            distance_to_exit_now = self.goal_dist

        best_frontier = None
        best_score = float("inf")

        for row, col in frontiers:
            world_x = origin.x + (col + 0.5) * res
            world_y = origin.y + (row + 0.5) * res
            distance_to_robot = hypot(
                world_x - robot_xy[0],
                world_y - robot_xy[1],
            )

            if goal_xy is not None:
                distance_to_exit = hypot(goal_xy[0] - world_x, goal_xy[1] - world_y)
            elif distance_to_exit_now is not None:
                distance_to_exit = distance_to_exit_now + distance_to_robot
            else:
                distance_to_exit = float("inf")

            score = exit_weight * distance_to_exit + robot_weight * distance_to_robot
            if score < best_score:
                best_score = score
                best_frontier = (row, col)

        return best_frontier

    def _build_step_pose(
        self,
        robot_xy: tuple[float, float],
        frontier: tuple[int, int],
    ) -> Optional[PoseStamped]:
        if self._map is None:
            return None

        origin = self._map.info.origin.position
        res = self._map.info.resolution

        row, col = frontier
        target_x = origin.x + (col + 0.5) * res
        target_y = origin.y + (row + 0.5) * res

        if not self._is_within_map(target_x, target_y):
            return None

        pose = PoseStamped()
        pose.header.frame_id = self._map.header.frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = target_x
        pose.pose.position.y = target_y
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        return pose

    def _get_robot_xy(self) -> Optional[tuple[float, float]]:
        if self._map is None:
            return None

        try:
            transform = self.tf_buffer.lookup_transform(
                self._map.header.frame_id,
                "base_link",
                Time(),
            )
        except TransformException as exc:
            self.get_logger().debug(f"TF lookup failed: {exc}")
            return None

        translation = transform.transform.translation
        return (translation.x, translation.y)

    def _pose_in_map_frame(self, pose: PoseStamped) -> Optional[PoseStamped]:
        if self._map is None or not self._map.header.frame_id:
            return pose

        target_frame = self._map.header.frame_id
        source_frame = pose.header.frame_id or target_frame
        if source_frame == target_frame:
            if not pose.header.frame_id:
                pose.header.frame_id = target_frame
            return pose

        try:
            return self.tf_buffer.transform(
                pose,
                target_frame,
                timeout=Duration(seconds=0.2),
            )
        except TransformException as exc:
            self.get_logger().warning(
                f"Failed to transform goal from {source_frame} to {target_frame}: {exc}"
            )
            return None

    def _cancel_active_goal(self) -> None:
        if self._active_goal_handle is None:
            self.get_logger().debug("No active goal handle available to cancel.")
            self._nav_goal_active = False
            return

        cancel_future = self._active_goal_handle.cancel_goal_async()
        cancel_future.add_done_callback(self._on_cancel_complete)

    def _on_cancel_complete(self, future) -> None:
        success = False
        try:
            cancel_response = future.result()
            success = getattr(cancel_response, "return_code", 0) == 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"Nav2 goal cancellation failed: {exc}")

        if success:
            self.get_logger().info("Active Nav2 goal cancelled to accept updated target.")
            self._nav_goal_active = False
            self._active_goal_handle = None
            return

        self.get_logger().warning("Nav2 goal cancellation rejected; will wait for result.")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MazeSolverNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
