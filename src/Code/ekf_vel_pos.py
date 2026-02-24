# ekf_pos_vel.py
import numpy as np

class QuadPosVelEKF:
    """
    Simple EKF for 3D position + velocity:
      state x = [px, py, pz, vx, vy, vz]^T
    Process model: constant velocity
      p_{k+1} = p_k + v_k * dt
      v_{k+1} = v_k
    Measurement: position only
      z = [px, py, pz]^T + noise
    """

    def __init__(self, dt):
        self.dt = dt

        # State: [px, py, pz, vx, vy, vz]
        self.x = np.zeros(6, dtype=float)

        # State covariance
        self.P = np.eye(6) * 1.0

        # Process noise covariance (tune these)
        q_pos = 1e-3   # process noise on position
        q_vel = 1e-2   # process noise on velocity
        self.Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])

        # Measurement noise covariance (tune this too)
        r_pos = 5e-3   # measurement noise on position
        self.R = np.diag([r_pos, r_pos, r_pos])

        # Pre-allocate matrices
        self.F = np.eye(6)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # H maps state -> position measurement
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.I = np.eye(6)

    def set_state(self, pos, vel=None, P0=None):
        """
        Initialize filter.
        pos: (3,) array-like
        vel: (3,) array-like or None -> defaults to zero
        P0:  (6x6) initial covariance or None -> default large
        """
        pos = np.asarray(pos, dtype=float).reshape(3)
        if vel is None:
            vel = np.zeros(3, dtype=float)
        else:
            vel = np.asarray(vel, dtype=float).reshape(3)

        self.x[0:3] = pos
        self.x[3:6] = vel

        if P0 is not None:
            self.P = np.array(P0, dtype=float)
        else:
            # fairly large initial uncertainty
            self.P = np.diag([0.1, 0.1, 0.1, 0.5, 0.5, 0.5])

    def predict(self):
        """
        EKF prediction step using constant-velocity model.
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        """
        EKF measurement update with position measurement z (3,)
        """
        z = np.asarray(z, dtype=float).reshape(3)

        # Innovation
        y = z - (self.H @ self.x)

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ y

        # Covariance update (Joseph form optional)
        self.P = (self.I - K @ self.H) @ self.P

    def get_state(self):
        """
        Returns (pos, vel) where each is a (3,) numpy array
        """
        pos = self.x[0:3].copy()
        vel = self.x[3:6].copy()
        return pos, vel
