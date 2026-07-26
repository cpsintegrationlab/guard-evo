import os
import sys
import hydra
import dataclasses

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.BiGlucose import  BiGlucose, BiGlucoseConfig
from job.job_config import JobConfig
from agent.OffPolicyRL.SAC import SACAgent, SACConfig
from agent.utils import seed_everything, setup_environment, setup_logger
from tensorboardX import SummaryWriter

logger = setup_logger()

@dataclasses.dataclass
class AllConfig:
    GymParams: BiGlucoseConfig = dataclasses.field(default_factory=BiGlucoseConfig)
    AgentParams: SACConfig = dataclasses.field(default_factory=SACConfig)
    JobParams: JobConfig = dataclasses.field(default_factory=JobConfig)


@hydra.main(version_base=None, config_path="../config", config_name='BiGlucoseBase')
def run(cfg: AllConfig) -> None:
    setup_environment(cfg)
    cfg.JobParams.output_path = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    seed_everything(cfg.JobParams.seed)
    writer = SummaryWriter(os.path.join(cfg.JobParams.output_path, cfg.JobParams.job_name))
    env = BiGlucose()

    if cfg.JobParams.experiment_name == 'base':
        from job.experiments.base import train
        observation_dim = env.observation_space.shape[0]
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        train(agent, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'augobs':
        from job.experiments.augobs import train
        observation_dim = env.observation_space.shape[0] * cfg.GymParams.TaskParams.context_horizon
        observation_dim += env.action_space.shape[0] * (cfg.GymParams.TaskParams.context_horizon - 1)
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        train(agent, env, writer, cfg)
    else:
        print("Experiment name not recognized. Please check the configuration.")


if __name__ == '__main__':
    run()