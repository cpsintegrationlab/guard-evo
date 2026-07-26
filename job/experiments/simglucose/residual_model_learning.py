import copy

from agent.utils import setup_logger, log_info
from agent.OffPolicyRL.ReplayBuffer import ReplayMemory
import numpy as np
logger = setup_logger()


def train_loop(agent, dynamic_model, ana_model, env, writer, cfg):
    logger.info("Start evaluating the agent...")
    accumulated_return_list = []
    episode_length_list = []
    dataset = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    global_step = 0
    eval_flag = False

    while global_step < cfg.AgentParams.total_training_steps:
        obs = env.reset()
        episodic_return = []

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):
            tracking_error = env.get_tracking_error()
            # here we use the model_based agent, therefore no need to map action into pump action
            action = agent.get_action(tracking_error).squeeze()
            ana_prediction = ana_model.step(env.control_state, action)
            obs_next, r, terminations, infos = env.step(action)

            state_next = env.control_state
            input_x = obs.flatten().tolist() + [action] + tracking_error.tolist()  # historical obs + action + tracking error
            output_y = (state_next - ana_prediction).tolist() # predict the residual part

            dataset.add([input_x, output_y])

            episodic_return.append(r)
            obs = copy.deepcopy(obs_next)

            global_step += 1

            if global_step % cfg.GymParams.TaskParams.evaluation_period == 0:
                eval_flag = True

            if dataset.get_size() > cfg.NeuralModelParams.learning_starts:
                if global_step % cfg.NeuralModelParams.model_learning_period == 0:
                    for _ in range(cfg.NeuralModelParams.epochs):
                        mini_batch = dataset.sample(cfg.NeuralModelParams.batch_size)
                        model_info = dynamic_model.optimize(mini_batch)
                        log_info(writer, global_step, model_info, 'model_learning', period=100)
            if terminations:
                break

        accumulated_return_list.append(sum(episodic_return))
        episode_length_list.append(len(episodic_return))

        if eval_flag:
            evaluation(env, agent, dynamic_model, ana_model, cfg, writer, global_step)
            eval_flag = False

def evaluation(env, agent, neural_dynamic_model, ana_model, cfg, writer, global_steps):

    error_list = []
    relative_error = []
    eval_buffer = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    eval_steps = 0
    all_returns = []

    while eval_steps < cfg.NeuralModelParams.n_steps_to_eval:

        obs = env.reset()
        episodic_return = []

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            tracking_error = env.get_tracking_error()
            action = agent.get_action(tracking_error).squeeze()
            ana_prediction = ana_model.step(env.control_state, action)

            obs_next, r, terminations, infos = env.step(action)

            state_next = env.control_state
            input_x = obs.flatten().tolist() + [action] + tracking_error.tolist()  # historical obs + action + tracking error
            label_y = state_next

            eval_buffer.add([input_x, label_y, ana_prediction])

            episodic_return.append(r)
            obs = copy.deepcopy(obs_next)
            eval_steps += 1

            if terminations:
                break

        all_returns.append(sum(episodic_return))

    # point-wise evaluation for the whole dataset
    minibatch = eval_buffer.sample(eval_buffer.get_size())
    inputs = minibatch[0]
    labels = minibatch[1]
    bases = minibatch[2]
    predictions = neural_dynamic_model.predict(inputs, "test")
    predictions += bases
    prediction_error = neural_dynamic_model.eval(predictions, labels)

    pred_err = np.linalg.norm(predictions - labels, axis=1)
    label_norm = np.linalg.norm(labels, axis=1) + 1e-6
    prediction_relative_error = np.mean(pred_err / label_norm)

    error_list.append(prediction_error)
    relative_error.append(prediction_relative_error)

    mean_error = np.mean(error_list)
    rel_error = np.mean(relative_error)
    writer.add_scalar("model_evaluation/mean_error", mean_error, global_steps)
    writer.add_scalar("model_evaluation/relative_error", rel_error, global_steps)
    writer.add_scalar("model_evaluation/average_return", np.mean(all_returns), global_steps)

    # evaluation over a short horizon
    n_traj_seg = 0
    prediction_error_all_seg = []
    while n_traj_seg < cfg.NeuralModelParams.n_traj_seg_to_eval:

        obs = env.reset()
        tracking_error = env.control_state - env.model_based_equilibrium

        model_obs = copy.deepcopy(obs.flatten().tolist())
        model_tracking_error = copy.deepcopy(tracking_error)
        prediction_error_seg = []

        for _ in range(cfg.NeuralModelParams.model_rollout_horizon):

            # advance real env
            tracking_error = env.get_tracking_error()
            action = agent.get_action(tracking_error).squeeze()
            ana_prediction = ana_model.step(env.control_state, action)
            obs_next, r, terminations, infos = env.step(action)
            next_state = copy.deepcopy(env.control_state)

            # advance learned env
            model_action = agent.get_action(model_tracking_error).squeeze()
            model_input = np.concatenate([model_obs, [model_action], model_tracking_error])
            model_input = np.array(model_input).reshape(1, -1)
            model_prediction = neural_dynamic_model.predict(model_input, "test")
            model_prediction += ana_prediction

            prediction_error = model_prediction - next_state
            prediction_error_seg.append(np.linalg.norm(prediction_error))

            model_tracking_error = model_prediction - env.model_based_equilibrium
            new_obs = [model_prediction[0], model_action]
            # update observation use predicted one
            model_obs = np.append(model_obs, new_obs)[2:] # discard the oldest observation

            if terminations:
                break

        prediction_error_all_seg.append(np.mean(prediction_error_seg))  # here is mean error over the horizon, we should also plot the summation over the horizon
        prediction_error_all_seg.append(np.sum(prediction_error_seg))
        n_traj_seg += 1

    writer.add_scalar("model_evaluation/mean_horizon_error", np.mean(prediction_error_all_seg), global_steps)
    writer.add_scalar("model_evaluation/sum_horizon_error", np.mean(prediction_error_all_seg), global_steps)














