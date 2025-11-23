"""
4-Wheel Robot Kinematic Model
Implements bicycle-model analogue with ICR on robot's y-axis
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class RobotState:
    """Robot state: pose and wheel states"""
    x: float  # global x position
    y: float  # global y position
    theta: float  # orientation angle (radians, 0 = East/X+)
    v: float  # base velocity (m/s)
    delta_fl: float  # front-left steering angle
    delta_fr: float  # front-right steering angle
    delta_rl: float  # rear-left steering angle
    delta_rr: float  # rear-right steering angle


@dataclass
class RobotParams:
    """Robot physical parameters"""
    wheelbase: float = 0.5  # distance between front and rear axles (m) - X dimension
    track_width: float = 0.4  # distance between left and right wheels (m) - Y dimension
    wheel_radius: float = 0.1  # wheel radius (m)
    max_steering_angle: float = np.pi / 3  # ±60 degrees
    max_steering_rate: float = 0.5  # rad/s
    max_acceleration: float = 2.0  # m/s²
    max_velocity: float = 2.0  # m/s


class FourWheelKinematics:
    """
    4-wheel robot kinematic model with ICR on robot's y-axis.
    
    Coordinate Frame (Robot):
    - X: Forward
    - Y: Left
    - Z: Up
    
    Control input: (curvature κ, velocity v)
    ICR constraint: ICR lies on robot's y-axis (x=0 in robot frame)
    """
    
    def __init__(self, params: Optional[RobotParams] = None):
        self.params = params or RobotParams()
        self.state = RobotState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        
    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0):
        """Reset robot to initial pose"""
        self.state = RobotState(x, y, theta, 0.0, 0.0, 0.0, 0.0, 0.0)
        
    def get_icr_y(self, curvature: float) -> float:
        """
        Compute ICR y-coordinate in robot frame.
        ICR lies on robot's y-axis: (0, y_icr) in robot frame.
        
        κ = 1/R. R is signed distance from center to ICR.
        Positive curvature (Left turn) -> ICR on +Y axis.
        """
        if abs(curvature) < 1e-6:
            return np.inf
        return 1.0 / curvature
    
    def compute_wheel_steering_angles(self, curvature: float) -> Tuple[float, float, float, float]:
        """
        Compute steering angles for all 4 wheels given curvature.
        
        Wheels must align with the tangent of the circle centered at ICR.
        Frame: X=Forward, Y=Left.
        Wheel FL: (L/2, W/2)
        ICR: (0, R) where R = 1/curvature
        
        Steering angle δ is measured from X-axis (Forward).
        tan(δ) = x_wheel / (R - y_wheel)  [Geometry derivation]
        """
        if abs(curvature) < 1e-6:
            return 0.0, 0.0, 0.0, 0.0
        
        R = 1.0 / curvature
        L_half = self.params.wheelbase / 2
        W_half = self.params.track_width / 2
        
        # Calculate steering angle for each wheel using geometry
        # The wheel is at (x, y). ICR is at (0, R).
        # The vector from ICR to Wheel is (x, y-R).
        # Velocity is perpendicular to this vector.
        # Tangent angle = atan2(x, R-y)
        
        # Front Left (x=L/2, y=W/2)
        delta_fl = np.arctan2(L_half, R - W_half)
        
        # Front Right (x=L/2, y=-W/2)
        delta_fr = np.arctan2(L_half, R - (-W_half))
        
        # Rear Left (x=-L/2, y=W/2)
        # Note: Rear wheels turn opposite to front wheels for ICR on Y-axis (x=0)
        delta_rl = np.arctan2(-L_half, R - W_half)
        
        # Rear Right (x=-L/2, y=-W/2)
        delta_rr = np.arctan2(-L_half, R - (-W_half))
        
        return delta_fl, delta_fr, delta_rl, delta_rr
    
    def apply_steering_rate_limit(self, desired_deltas: Tuple[float, float, float, float], 
                                  dt: float) -> Tuple[float, float, float, float]:
        """Apply steering rate limits to desired steering angles"""
        current = (self.state.delta_fl, self.state.delta_fr, 
                   self.state.delta_rl, self.state.delta_rr)
        max_change = self.params.max_steering_rate * dt
        
        limited = []
        for desired, current_val in zip(desired_deltas, current):
            # Handle angle wrapping if necessary (though steering is usually constrained < 90 deg)
            change = desired - current_val
            change = np.clip(change, -max_change, max_change)
            
            new_val = current_val + change
            # Clip to max steering angle
            new_val = np.clip(new_val, -self.params.max_steering_angle, self.params.max_steering_angle)
            limited.append(new_val)
        
        return tuple(limited)
    
    def apply_acceleration_limit(self, desired_velocity: float, dt: float) -> float:
        """Apply acceleration limit to desired velocity"""
        max_change = self.params.max_acceleration * dt
        change = desired_velocity - self.state.v
        change = np.clip(change, -max_change, max_change)
        new_velocity = self.state.v + change
        return np.clip(new_velocity, -self.params.max_velocity, self.params.max_velocity)
    
    def step(self, curvature: float, velocity: float, dt: float = 0.1):
        """
        Update robot state given control input (curvature, velocity).
        """
        # Apply limits
        v_new = self.apply_acceleration_limit(velocity, dt)
        
        delta_fl_desired, delta_fr_desired, delta_rl_desired, delta_rr_desired = \
            self.compute_wheel_steering_angles(curvature)
        
        delta_fl, delta_fr, delta_rl, delta_rr = \
            self.apply_steering_rate_limit(
                (delta_fl_desired, delta_fr_desired, delta_rl_desired, delta_rr_desired),
                dt
            )
        
        # Update state
        self.state.delta_fl = delta_fl
        self.state.delta_fr = delta_fr
        self.state.delta_rl = delta_rl
        self.state.delta_rr = delta_rr
        self.state.v = v_new
        
        # Kinematic update (Odometry)
        if abs(curvature) < 1e-6:
            dx = v_new * np.cos(self.state.theta) * dt
            dy = v_new * np.sin(self.state.theta) * dt
            dtheta = 0.0
        else:
            # v = omega * R -> omega = v * curvature
            omega = v_new * curvature
            dtheta = omega * dt
            
            # Exact integration for constant curvature arc
            # x_new = x + R * (sin(theta + dtheta) - sin(theta))
            # y_new = y - R * (cos(theta + dtheta) - cos(theta))
            R = 1.0 / curvature
            sin_t = np.sin(self.state.theta)
            cos_t = np.cos(self.state.theta)
            sin_t_dt = np.sin(self.state.theta + dtheta)
            cos_t_dt = np.cos(self.state.theta + dtheta)
            
            dx = R * (sin_t_dt - sin_t)
            dy = -R * (cos_t_dt - cos_t)
        
        self.state.x += dx
        self.state.y += dy
        self.state.theta += dtheta
        
        # Normalize theta to [-pi, pi]
        self.state.theta = (self.state.theta + np.pi) % (2 * np.pi) - np.pi
    
    def get_state(self) -> RobotState:
        return self.state
    
    def get_wheel_positions(self) -> np.ndarray:
        """
        Get wheel positions in global frame.
        Returns: (4, 2) array of [x, y] positions for each wheel
        """
        L_half = self.params.wheelbase / 2
        W_half = self.params.track_width / 2
        
        # Wheel positions in robot frame (X=Forward, Y=Left)
        # FL, FR, RL, RR
        wheel_positions_robot = np.array([
            [L_half, W_half],    # FL
            [L_half, -W_half],   # FR
            [-L_half, W_half],   # RL
            [-L_half, -W_half]   # RR
        ])
        
        # Transform to global frame
        cos_t = np.cos(self.state.theta)
        sin_t = np.sin(self.state.theta)
        R = np.array([[cos_t, -sin_t],
                      [sin_t, cos_t]])
        
        # p_global = R * p_robot + p_base
        wheel_positions_global = (R @ wheel_positions_robot.T).T
        wheel_positions_global[:, 0] += self.state.x
        wheel_positions_global[:, 1] += self.state.y
        
        return wheel_positions_global
    
    def get_icr_position(self) -> Optional[Tuple[float, float]]:
        """Get ICR position in global frame."""
        # Estimate curvature from steering angles (average of front wheels geometry)
        # tan(delta_fl) = L / (R - W)
        # R = L/tan(delta) + W
        if abs(self.state.delta_fl) < 0.01:
            return None
            
        # Reconstruct approximate curvature/ICR from current state for visualization
        # Using simple avg of front/rear or just kinematics formula
        # Since we store curvature implicitly via steering, we can just recalculate 
        # what curvature would produce these angles, or just use the steering to find intersection.
        
        # Let's use the geometric definition: Intersection of wheel normals.
        # Or simpler: just transform (0, 1/kappa) if we knew kappa.
        # We don't store kappa in state, but we can approximate it.
        
        # Approx from Front Left: R ≈ L / tan(delta_fl) + W
        # This is noisy if wheels are transitioning.
        # Let's use a robust method:
        # ICR is on Y-axis (x=0) in robot frame.
        # y_icr = L / tan(delta_fl) + W_half? No.
        # tan(delta) = x / (y_icr - y). x=L, y=W.
        # y_icr - y = x / tan(delta)
        # y_icr = x / tan(delta) + y
        
        if abs(self.state.delta_fl) < 1e-3:
             return None
             
        L = self.params.wheelbase / 2
        W = self.params.track_width / 2
        y_icr_robot = L / np.tan(self.state.delta_fl) + W
        
        # Transform to global
        cos_t = np.cos(self.state.theta)
        sin_t = np.sin(self.state.theta)
        
        # Rotate (0, y_icr)
        gx = 0 * cos_t - y_icr_robot * sin_t + self.state.x
        gy = 0 * sin_t + y_icr_robot * cos_t + self.state.y
        
        return (gx, gy)
