from operator import truediv

import numpy as np
from collections import deque
ACTION_BOUND = 1.0 # here we don't need to enforce the action bound as we did in the LMIs, which is [-0.5, 0.5]
F = np.array([[0.0039, -19.3490,  -0.0027]]) / ACTION_BOUND # feedback law for the safe controller


MATRIX_P = np.array([[1.031108425019900e-04, -0.089604000900043, -1.296368239254974e-05],
                     [-0.089604000900043, 2.580944118516063e+03, 0.373403081092007],
                     [-1.296368239254974e-05, 0.373403081092007, 1.540230239526245e-04]])

SAFE_CONTROLLER_STEP = 10  # think of distance|safe value based switching
SAFE_CONTROLLER_ACTIVATE_THRESHOLD = 1.0

SYSTEM_A = np.array([[0.9512, -649.5046, -0.0365],
                     [0., 0.9315, 9.0998e-05],
                     [0., 0, 0.3679]])

SYSTEM_B = np.array([[-0.0662, 2.69e-04, 3.1606]])



def safety_violation_condition(state):
    x = state[0]
    theta = state[2]
    if abs(x) >= 0.9 or abs(theta) >= 0.8:
        return True
    else:
        return False



class GlucoseHistoryWindow:
    def __init__(self, window_size=12) -> None:
        self.obs_queue = deque(maxlen=window_size)

    def reset(self, features):  # reset with the initial glucose value
        # features include the initial glucose value and insulin value
        # it is a list or array with length 2 [glucose, insulin]
        self.obs_queue.extend([features] * self.obs_queue.maxlen)

    def add_his(self, features):
        self.obs_queue.append(features)

    def get_obs(self):
        return np.array(self.obs_queue)


class ModelbasedAgent:
    def __init__(self, feedback_law=F, action_low=0, action_high=1, safe_duty_steps=5, self_paced=False):
        self.feedback_law = feedback_law
        self.matrix_P = MATRIX_P
        self.action_low= action_low
        self.action_high= action_high
        self.trigger_time = 0
        self.safe_duty_steps = safe_duty_steps
        self.remaining_safe_step = 0
        self.history_length = 10
        self.trigger_rate_history = deque(maxlen=self.history_length)
        self.trigger_rate_history.extend([1.0] * self.history_length)
        self.safety_level = 1.0 if not self_paced else 0.5 # in self-paced learning, we start from a lower safety level


    def get_action(self, tracking_error):
        action_abs = np.dot(self.feedback_law, tracking_error)
        action_abs = np.clip(action_abs, self.action_low, self.action_high)
        return action_abs

    def safety_switch_on(self, tracking_error):
        safety_value = tracking_error @ MATRIX_P @ tracking_error.T
        if safety_value > self.safety_level:
            self.trigger_time += 1
            return True
        else:
            return False

    def reset(self):
        self.remaining_safe_step = 0
        self.trigger_time = 0

    def update_his(self, cur_trigger_rate):
        self.trigger_rate_history.append(cur_trigger_rate)


    def update_level(self, cur_trigger_rate,
                     target=0.5,
                     up_step=0.1,
                     down_step=0.05,
                     std_thres=0.25,
                     min_level=0.3,
                     max_level=1.0):
        self.update_his(cur_trigger_rate)

        mean_rate = np.mean(self.trigger_rate_history)
        std_rate  = np.std(self.trigger_rate_history)

        if mean_rate < target and std_rate < std_thres:
            self.safety_level += up_step

        elif mean_rate > target or std_rate >= std_thres:
            self.safety_level -= down_step

        self.safety_level = float(np.clip(self.safety_level, min_level, max_level))


class AnalyticalModel:
    """
    Continuous-time Bergman-style model stepped with RK4.
    """

    def __init__(
        self,
        p1=0.01,
        p2=0.0142,
        p3=0.00003,
        n=0.2,
        Gb=138.0,
        Ib=7.0,
        period=5.0,          # sampling period (minutes)
    ):
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.n = n
        self.Gb = Gb
        self.Ib = Ib
        self.sample_period = float(period)

    # ---- continuous-time dynamics ----
    def _f(self, x, u):
        """
        x = [G, X, I]
        u = [D, aI]
        returns dx/dt
        """
        G, X, I = x
        # _, aI = u
        aI = u
        D = 0 # no meal disturbance

        dG = -self.p1 * (G - self.Gb) - G * X + D
        dX = -self.p2 * X + self.p3 * (I - self.Ib)
        dI = -self.n  * (I - self.Ib) + aI

        return np.array([dG, dX, dI], dtype=np.float64)

    # ---- RK4 integrator ----
    def _rk4_step(self, x, u, dt):
        k1 = self._f(x, u)
        k2 = self._f(x + 0.5 * dt * k1, u)
        k3 = self._f(x + 0.5 * dt * k2, u)
        k4 = self._f(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


    def step(self, state, action):
        """
        Discrete-time step:
            x_{k+1} = Phi(x_k, u_k)
        """
        state = np.asarray(state, dtype=np.float64)
        action = np.asarray(action, dtype=np.float64)
        next_state = self._rk4_step(state, action, self.sample_period)
        return next_state
    #
    # def step(self, state, action):
    #     """
    #     Forward Euler step:
    #         x_{k+1} = x_k + dt * f(x_k, u_k)
    #     """
    #     state = np.asarray(state, dtype=np.float64)
    #     action = np.asarray(action, dtype=np.float64)
    #     dt = self.sample_period
    #     next_state = state + dt * self._f(state, action)
    #     return next_state

