import numpy as np

class BergmanEKF:
    def __init__(self, dt, Q, R, p1, p2, p3, n, Gb, Ib, Dt=0):
        """
        EKF for Bergman minimal model.
        State: [x1, x2, x3] = [G-Gb, X, I-Ib]
        Measurement: G
        """
        self.dt = dt

        # physiological parameters
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.n  = n
        self.Gb = Gb
        self.Ib = Ib
        self.Dt = Dt   # meal disturbance (if known, else 0)

        # Noise covariances
        self.Q = Q      # process noise (3×3)
        self.R = R      # measurement noise (scalar)

        # Init state estimate
        self.x_hat = np.zeros(3)          # [G-Gb, X, I-Ib]
        self.P = 1e-2 * np.eye(3)

        # measurement matrix
        self.C = np.array([[1., 0., 0.]])

    # ----------------------------------------------------------------------
    #   NONLINEAR State Dynamics for Prediction
    # ----------------------------------------------------------------------
    def f(self, x, u):
        x1, x2, x3 = x
        dx1 = -self.p1*x1 - (x1 + self.Gb)*x2 + self.Dt
        dx2 = -self.p2*x2 + self.p3*x3
        dx3 = -self.n*x3 + u
        return np.array([dx1, dx2, dx3])

    # ----------------------------------------------------------------------
    #   Jacobian A = ∂f/∂x
    # ----------------------------------------------------------------------
    def jacobian_A(self, x):
        x1, x2, x3 = x
        A = np.array([
            [-self.p1 - x2,   -(x1 + self.Gb),    0],
            [0,               -self.p2,           self.p3],
            [0,               0,                 -self.n]
        ])
        return A

    # ----------------------------------------------------------------------
    #   EKF Step
    # ----------------------------------------------------------------------
    def step(self, G_meas, u):
        dt = self.dt
        x = self.x_hat

        # ---------------------
        # 1. Prediction
        # ---------------------
        A = self.jacobian_A(x)
        x_pred = x + self.f(x, u) * dt
        P_pred = A @ self.P @ A.T + self.Q

        # ---------------------
        # 2. Measurement update
        # ---------------------
        y_pred = self.C @ x_pred
        y = np.array([[G_meas - self.Gb]])  # convert G to deviation x1

        # innovation
        innov = y - y_pred

        S = self.C @ P_pred @ self.C.T + self.R
        K = P_pred @ self.C.T @ np.linalg.inv(S)

        x_new = x_pred + (K @ innov).flatten()
        P_new = (np.eye(3) - K @ self.C) @ P_pred

        # Save and output
        self.x_hat = x_new
        self.P = P_new

        return x_new.copy()   # returns [G-Gb, X, I-Ib]
