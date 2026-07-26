import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from types import SimpleNamespace

import yaml

from envs.SimGlucose.t1denv import T1DEnv
from agent.utils import setup_environment


def _dict_to_ns(d):
	if isinstance(d, dict):
		return SimpleNamespace(**{k: _dict_to_ns(v) for k, v in d.items()})
	if isinstance(d, list):
		return [_dict_to_ns(x) for x in d]
	return d

cfg_path = '/home/ippc/devel/tri-evo/config/SimGlucoseBase.yaml'

with open(cfg_path, 'r') as f:
	cfg_dict = yaml.safe_load(f)

cfg = _dict_to_ns(cfg_dict)

setup_environment(cfg)

env = T1DEnv(args=cfg.GymParams.SimulationParams, mode=cfg.JobParams.run_mode, worker_id=0)

obs = env.reset()
# pump_action = 0
# next_obs, rewards, terminations, infos = env.step(pump_action)
# print('patient state from info:', len(infos['patient_state']))
# print(infos['patient_state'])
patient = env.env.env.patient
paitent_state = patient.state
print('paitent state from env:', len(paitent_state))
print(paitent_state)
print(env.control_state)

print('G (mg/kg):', paitent_state[12])
print('G (mg/dl):', paitent_state[12] / patient._params.Vg)
print('I (pmol/kg):', paitent_state[5])
print('I (pmol/L):', paitent_state[5] / patient._params.Vi)
print('I (uU/mL):', paitent_state[5] / (patient._params.Vi * 6))
print('X from patient state:', paitent_state[6])

# print('cgm from env:', env.env.env.CGM_hist[-1])
# print('bg from env:', env.env.env.BG_hist[-1])
