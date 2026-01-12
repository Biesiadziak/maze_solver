from typing import Optional
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import Buffer, TransformListener, TransformBroadcaster
import numpy as np
from scipy.optimize import least_squares

class PointOptimizeNode(Node):
    """Node with timer, subscription to /referee/distance_left, and broadcasts base_link TF."""

    def __init__(self) -> None:
        super().__init__("point_optimize_node")
        self.distance_left: Optional[float] = None
        self.robot_position: Optional[tuple[float, float, float]] = None
        self.anchors: list[tuple[float, float]] = []
        self.distances: list[float] = []
        self._last_recorded_distance: Optional[float] = None
        self._latest_estimate: Optional[tuple[float, float]] = None

        self.tf_broadcaster = TransformBroadcaster(self)
        self.estimated_frame = "goal"
        self.goal_pub = self.create_publisher(PoseStamped, "/maze_solver/goal_pose", 10)

        self.subscription = self.create_subscription(
            Float32,
            "/referee/distance_left",
            self.distance_callback,
            10,
        )

        self.timer = self.create_timer(1.0, self.timer_callback)

    def distance_callback(self, msg: Float32) -> None:
        self.distance_left = msg.data
        if not hasattr(self, "_tf_buffer"):
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self)

        try:
            transform = self._tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
            translation = transform.transform.translation
            self.robot_position = (translation.x, translation.y, translation.z)
            self.get_logger().debug(f"Robot position: {self.robot_position}")
            
        except Exception as exc:
            self.get_logger().warning(f"Unable to lookup robot position: {exc}")
            self.robot_position = None
        self.get_logger().debug(f"Received distance_left: {self.distance_left}")

        if self.robot_position is None:
            self.get_logger().debug("Skipping sample storage; robot pose unavailable.")
            return

        if (
            self._last_recorded_distance is None
            or abs(self.distance_left - self._last_recorded_distance) > 0.3
        ):
            x_pos, y_pos, _ = self.robot_position
            self.anchors.append((x_pos, y_pos))
            self.distances.append(self.distance_left)
            self._last_recorded_distance = self.distance_left
            self.get_logger().info(
                f"Stored measurement #{len(self.distances)} at ({x_pos:.2f}, {y_pos:.2f}) with distance {self.distance_left:.2f}"
            )
        else:
            self.get_logger().debug(
                f"Distance change {abs(self.distance_left - self._last_recorded_distance):.2f} <= 0.5; not appending samples."
            )

    def timer_callback(self) -> None:
        self.get_logger().info(
            f"Distance left: {self.distance_left if self.distance_left is not None else 'unknown'}"
        )
        self.get_logger().info(
            f"Robot position: {self.robot_position if self.robot_position is not None else 'unknown'}"
        )
        if len(self.distances) < 3:
            self.get_logger().debug("Need at least 3 measurements to run optimization.")
            return

        anchors = np.array(self.anchors)
        distances = np.array(self.distances)

        # Use the centroid of collected anchors as a reasonable initial guess.
        initial_guess = np.mean(anchors, axis=0)

        result = least_squares(
            residuals,
            initial_guess,
            args=(anchors, distances)
        )

        x_est, y_est = result.x
        self.get_logger().info(f"Estimated position: ({x_est:.3f}, {y_est:.3f})")
        self._latest_estimate = (x_est, y_est)
        self._broadcast_estimated_pose(x_est, y_est)
        self._publish_goal_pose(x_est, y_est)
        
    def _broadcast_estimated_pose(self, x: float, y: float) -> None:
        """Publish the estimated robot pose as a TF frame for visualization."""
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = "map"
        transform.child_frame_id = self.estimated_frame
        transform.transform.translation.x = float(x)
        transform.transform.translation.y = float(y)
        transform.transform.translation.z = 0.0
        transform.transform.rotation.x = 0.0
        transform.transform.rotation.y = 0.0
        transform.transform.rotation.z = 0.0
        transform.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(transform)

    def _publish_goal_pose(self, x: float, y: float) -> None:
        """Publish the estimated pose so other nodes can consume it."""
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "map"
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = 1.0
        self.goal_pub.publish(pose)
        self.get_logger().info(
            f"Published goal pose for maze solver at ({x:.2f}, {y:.2f})."
        )

def residuals(p, anchors, distances):
    """
    p         : [x, y] (unknown position)
    anchors   : Nx2 array of anchor positions
    distances : N array of measured distances
    """
    x, y = p
    return np.sqrt((anchors[:, 0] - x)**2 +
                (anchors[:, 1] - y)**2) - distances

def main(args=None) -> None:
    rclpy.init(args=args)
    node = PointOptimizeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()