import numpy as np
from gym import spaces
from envs.SimGlucose.utils.utils import get_env

class T1DEnv:
    def __init__(self, args, mode, worker_id):
        self.args = args
        self.worker_mode = mode
        self.worker_id = worker_id
        self.state = 0
        self.env = get_env(args, worker_id=worker_id, env_type=mode)  # setup environment
        self.reset()
        self.control_state = np.array([110, 0., 7], dtype=np.float32)  # will be updated in the reset function and step function
        self.model_based_equilibrium = np.array([110, 0., 7], dtype=np.float32) # double check, this is used for model based design

    def reset(self):
        self.state = self.env.reset()
        # print("rescaling_factor insulin:", self.env.env.patient._params.Vi * 6)
        self.control_state = np.array([self.env.cur_cgm, self.env.env.patient.state[6]/1000, self.env.env.patient.state[5]], dtype=np.float32)
        return self.state

    def step(self, action):
        state, reward, is_done, info = self.env.step(action)
        self.control_state = np.array([self.env.cur_cgm, self.env.env.patient.state[6]/1000, self.env.env.patient.state[5]], dtype=np.float32)

        if is_done:
            self.reset()

        return state, reward, is_done, info

    def render(self, mode='human', close=False):
        self.env.render(mode, close)

    def get_performance_score(self):
        # calculate average risk
        return np.mean(self.env.get_performance_score())

    def get_tracking_error(self):
        return self.control_state - self.model_based_equilibrium

    @property
    def action_space(self):
        return spaces.Box(low=self.args.insulin_min, high=self.args.insulin_max, shape=(1,))

    @property
    def observation_space(self):
        return spaces.Box(low=0, high=np.inf, shape=(1,))

