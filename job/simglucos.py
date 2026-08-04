import os
import sys
import hydra
import dataclasses


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from job.job_config import JobConfig
from agent.OffPolicyRL.SAC import SACAgent, SACConfig
from agent.utils import seed_everything, setup_environment, setup_logger
from tensorboardX import SummaryWriter
from envs.utils import ControlSpace
from envs.SimGlucose.t1denv import T1DEnv
from agent.ModelLearning.Mlpmodel_core import NeuralModelConfig

logger = setup_logger()
from datetime import datetime
import numpy as np

@dataclasses.dataclass
class AllConfig:
    GymParams: {}  # will be overloaded from yaml
    AgentParams: SACConfig = dataclasses.field(default_factory=SACConfig)
    JobParams: JobConfig = dataclasses.field(default_factory=JobConfig)
    NeuralModelParams: NeuralModelConfig = dataclasses.field(default_factory=NeuralModelConfig) # will be overloaded from yaml

@hydra.main(version_base=None, config_path="../config", config_name='SimGlucoseBase')
def run(cfg: AllConfig) -> None:
    setup_environment(cfg)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"simglucose_{cfg.GymParams.SimulationParams.patient_id}/{cfg.JobParams.job_name}/seed_{cfg.JobParams.seed}/{timestamp}"
    cfg.JobParams.output_path = os.path.join("outputs", run_name)
    seed_everything(cfg.JobParams.seed)

    writer = SummaryWriter(cfg.JobParams.output_path)

    env = T1DEnv(args=cfg.GymParams.SimulationParams, mode=cfg.JobParams.run_mode, worker_id=0)
    obs = env.reset()
    insulin_min = 0.0
    insulin_max = 0.5
    safe_duty_steps = 1
    control_space = ControlSpace(control_space_type="normal", insulin_min=insulin_min, insulin_max=insulin_max)

    from agent.Model_based.model_based_design_glucose import MATRIX_P, ModelbasedAgent
    observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[ 0]  # add tracking error information for fair comparison
    data_driven_meta_policy_path = "results/data_source/glucose/agent_model" # to update with the path to your pretrained model
    if cfg.JobParams.experiment_name == 'sac':
        # basic SAC training from scratch
        from job.experiments.simglucose.base import train
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        agent.action_mapper = control_space
        train(agent, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'data_driven_meta':
        from job.experiments.simglucose.base import evaluate, evaluate_steps_based
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        evaluate_steps_based(rl_agent, env, writer, cfg, 0)
    elif cfg.JobParams.experiment_name == 'data_driven_con':
        from job.experiments.simglucose.base import train
        # load pre-trained data-driven meta-policy and continue training in a new env
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        agent.action_mapper = control_space
        train(agent, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'safe_meta':
        from job.experiments.simglucose.safe import train
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        safe_agent = ModelbasedAgent(action_low=insulin_min, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        rl_agent.action_mapper = control_space
        train(rl_agent, safe_agent, env, writer, cfg,  inter_mode='standard')
    else:
        print("Experiment name not recognized. Please check the configuration.")

if __name__ == '__main__':
    run()