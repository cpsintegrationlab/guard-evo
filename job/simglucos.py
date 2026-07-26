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
    data_driven_meta_policy_path = "results/data_source/glucose/agent_model"
    if cfg.JobParams.experiment_name == 'sac':
        # basic SAC training from scratch
        from job.experiments.simglucose.base import train
        agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        agent.action_mapper = control_space
        train(agent, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'model_based_meta':
        from job.experiments.simglucose.model_based import evaluate, evaluate_step_based
        from agent.Model_based.model_based_design_glucose import ModelbasedAgent
        agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        evaluate_step_based(agent, env, writer, cfg, 0)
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
    elif cfg.JobParams.experiment_name == 'residual':
        from job.experiments.simglucose.residual import train
        # training a residual RL agent on top of a model-based safe agent
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent.action_mapper = control_space
        model_based_agent = ModelbasedAgent(action_low=insulin_min, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        train(rl_agent, model_based_agent, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'safe_meta':
        from job.experiments.simglucose.safe import train
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        safe_agent = ModelbasedAgent(action_low=insulin_min, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        rl_agent.action_mapper = control_space
        train(rl_agent, safe_agent, env, writer, cfg,  inter_mode='standard')
    elif cfg.JobParams.experiment_name == 'sp_safe_meta':
        from job.experiments.simglucose.safe import train
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        cfg.GymParams.TaskParams.self_paced_exploration = True
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        safe_agent = ModelbasedAgent(action_low=insulin_min, action_high=insulin_max, safe_duty_steps=safe_duty_steps, self_paced=True)
        rl_agent.action_mapper = control_space
        train(rl_agent, safe_agent, env, writer, cfg,  inter_mode='standard')
    elif cfg.JobParams.experiment_name == 'safe_residual':
        from job.experiments.simglucose.safe import train
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent.action_mapper = control_space
        # use shorter safe duty steps for residual RL
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        train(rl_agent, safe_agent, env, writer, cfg, inter_mode='residual')
    elif cfg.JobParams.experiment_name == 'sp_safe_residual':
        from job.experiments.simglucose.safe import train
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        cfg.GymParams.TaskParams.self_paced_exploration = True
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent.action_mapper = control_space
        # use shorter safe duty steps for residual RL
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps,self_paced=True)
        train(rl_agent, safe_agent, env, writer, cfg, inter_mode='residual')
    elif cfg.JobParams.experiment_name == 'safe_model_based_meta_rl':
        from job.experiments.simglucose.safe_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, inter_mode='standard')
    elif cfg.JobParams.experiment_name == 'safe_model_based_residual_rl':
        from job.experiments.simglucose.safe_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, inter_mode='residual')
    elif cfg.JobParams.experiment_name == 'safe_residual_model_based_meta_rl':
        from job.experiments.simglucose.safe_residual_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from agent.Model_based.model_based_design_glucose import AnalyticalModel
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        ana_model = AnalyticalModel()
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, ana_model, inter_mode='standard')
    elif cfg.JobParams.experiment_name == 'self_paced_safe_residual_model_based_meta_rl':
        from job.experiments.simglucose.safe_residual_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from agent.Model_based.model_based_design_glucose import AnalyticalModel
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, self_paced=True,
                                     safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        cfg.AgentParams.model_path = data_driven_meta_policy_path
        cfg.GymParams.TaskParams.self_paced_exploration = True
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        ana_model = AnalyticalModel()
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, ana_model, inter_mode='standard')
    elif cfg.JobParams.experiment_name == 'safe_residual_model_based_residual_rl':
        from job.experiments.simglucose.safe_residual_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from agent.Model_based.model_based_design_glucose import AnalyticalModel
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max,
                                     safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        ana_model = AnalyticalModel()
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, ana_model, inter_mode='residual')
    elif cfg.JobParams.experiment_name == 'self_paced_safe_residual_model_based_residual_rl':
        from job.experiments.simglucose.safe_residual_model_based_rl import train
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from agent.Model_based.model_based_design_glucose import AnalyticalModel
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max, self_paced=True, safe_duty_steps=safe_duty_steps)
        observation_dim = np.array(obs).flatten().shape[0] + MATRIX_P.shape[0]
        cfg.GymParams.TaskParams.self_paced_exploration = True
        control_space.pump_min = -0.25 # allow negative action for residual RL to modify the baseline action
        control_space.pump_max = 0.25 # scale down the RL action to be in [-0.25, 0.25]
        rl_agent = SACAgent(cfg.AgentParams, observation_dim, env.action_space.shape[0])
        rl_agent.action_mapper = control_space
        ana_model = AnalyticalModel()
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, ana_model, inter_mode='residual')
    elif cfg.JobParams.experiment_name == 'model_learning':
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from job.experiments.simglucose.model_learning import train_loop
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max)
        # the input of the model includes the normal observation + action + tracking error with n=n_obs + 4
        # the output of the model is the next state n=3
        # the data is generated by the model-based safe agent
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train_loop(safe_agent, dynamic_model, env, writer, cfg)
    elif cfg.JobParams.experiment_name == 'residual_model_learning':
        from agent.ModelLearning.Mlpmodel_core import DynamicModel, DynamicModelGaussian
        from agent.Model_based.model_based_design_glucose import AnalyticalModel
        from job.experiments.simglucose.residual_model_learning import train_loop
        model = DynamicModel if cfg.NeuralModelParams.model_mode == 'mse' else DynamicModelGaussian
        safe_agent = ModelbasedAgent(action_low=env.action_space.low, action_high=insulin_max)
        ana_model = AnalyticalModel()
        dynamic_model = model(np.array(obs).flatten().shape[0] + 4,
                                     3,
                                     cfg.NeuralModelParams.learning_rate,
                                     cfg.NeuralModelParams.layer_norm,
                                     cfg.NeuralModelParams.hidden_units)
        train_loop(safe_agent, dynamic_model, ana_model, env, writer, cfg)
    else:
        print("Experiment name not recognized. Please check the configuration.")

if __name__ == '__main__':
    run()