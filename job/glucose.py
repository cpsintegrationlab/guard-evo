import os
import sys
import hydra
import dataclasses

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.Glucose import Glucose, GlucoseConfig
from job.job_config import JobConfig
from agent.OffPolicyRL.SAC import SACAgent, SACConfig
from agent.utils import seed_everything, setup_environment, setup_logger
from tensorboardX import SummaryWriter
from envs.utils import ControlSpace
import numpy as np
logger = setup_logger()
from datetime import datetime
@dataclasses.dataclass
class AllConfig:
    GymParams: GlucoseConfig = dataclasses.field(default_factory=GlucoseConfig)
    AgentParams: SACConfig = dataclasses.field(default_factory=SACConfig)
    JobParams: JobConfig = dataclasses.field(default_factory=JobConfig)


@hydra.main(version_base=None, config_path="../config", config_name='GlucoseBase')
def run(cfg: AllConfig) -> None:
    setup_environment(cfg)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"glucose/{cfg.JobParams.job_name}/seed_{cfg.JobParams.seed}/{timestamp}"
    cfg.JobParams.output_path = os.path.join("outputs", run_name)
    seed_everything(cfg.JobParams.seed)
    writer = SummaryWriter(os.path.join(cfg.JobParams.output_path))


    env = Glucose(cfg.GymParams)
    insulin_min = 0.0
    insulin_max = 0.5
    control_space = ControlSpace(control_space_type="normal", insulin_min=insulin_min, insulin_max=insulin_max)
    obs, _ = env.reset()
    # data_driven_meta_policy_path = "results/data_source/glucose/agent_model_1000000"
    from agent.Model_based.model_based_design_glucose import MATRIX_P, ModelbasedAgent

    if cfg.JobParams.experiment_name == 'base':
        from job.experiments.glucose.base import train
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]  # add tracking error information for fair comparison
        # cfg.AgentParams.model_path = data_driven_meta_policy_path
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        agent.action_mapper = control_space
        train(agent, env, writer, cfg)

    # elif cfg.JobParams.experiment_name == 'augobs':
    #     from job.experiments.augobs import train
    #     observation_dim = env.observation_space.shape[0] * cfg.GymParams.TaskParams.context_horizon
    #     observation_dim += env.action_space.shape[0] * (cfg.GymParams.TaskParams.context_horizon - 1)
    #     agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
    #     train(agent, env, writer, cfg)
    else:
        print("Experiment name not recognized. Please check the configuration.")

if __name__ == '__main__':
    run()