import copy

from agent.OffPolicyRL.ReplayBuffer import ReplayMemory
from agent.utils import log_info, setup_logger
from envs.SimGlucose.utils.utils import termination_fuc
from envs.SimGlucose.reward_func import composite_reward as custom_reward
from tqdm import tqdm
from job.experiments.simglucose.safe import evaluate
import numpy as np

logger = setup_logger()

def interaction_step(obs, rl_agent, safe_agent, env, mode='train'):
    tracking_error = env.get_tracking_error()

    if safe_agent.safety_switch_on(env.get_tracking_error()):
        safe_agent.remaining_safe_step = safe_agent.safe_duty_steps

    if safe_agent.remaining_safe_step > 0:
        # use safe policy for n steps to avoid frequent switching
        action = safe_agent.get_action(tracking_error).squeeze()
        safe_agent.remaining_safe_step -= 1
        nominal_action = rl_agent.action_mapper.inverse_map(action)
        # map back to nominal action in [-1, 1] for off-policy RL training
        pump_action = action
    else:
        action = rl_agent.get_action(obs, mode=mode).squeeze()
        nominal_action = action
        pump_action = rl_agent.action_mapper.map(action)

    next_obs, rewards, terminations, infos = env.step(pump_action)
    return nominal_action, pump_action, next_obs, rewards, terminations, infos


def interaction_step_residual(obs, rl_agent, safe_agent, env, mode='train'):
    tracking_error = env.get_tracking_error()

    if safe_agent.safety_switch_on(env.get_tracking_error()):
        safe_agent.remaining_safe_step = safe_agent.safe_duty_steps

    if safe_agent.remaining_safe_step > 0:
        # use safe policy for n steps to avoid frequent switching
        action = safe_agent.get_action(tracking_error).squeeze()
        safe_agent.remaining_safe_step -= 1
        nominal_action = np.zeros_like(action) # in this case nominal action would be zero for off-policy RL training
        pump_action = action
    else:
        rl_action = rl_agent.get_action(obs, mode=mode).squeeze()
        nominal_action = rl_action
        action_prior = safe_agent.get_action(tracking_error).squeeze()
        pump_action = np.clip(rl_agent.action_mapper.map(rl_action) + action_prior,
                              0, rl_agent.action_mapper.pump_max)

    next_obs, rewards, terminations, infos = env.step(pump_action)
    return nominal_action, pump_action, next_obs, rewards, terminations, infos

def model_based_rl_train(replay_mem, cfg, rl_agent, safe_agent, env, dynamic_model, ana_model, writer, global_step, inter_mode):
    observations = replay_mem.sample(int(cfg.NeuralModelParams.batch_size * 0.25))[0]
    dim_err = len(env.get_tracking_error())
    H = cfg.NeuralModelParams.model_rollout_horizon
    B, obs_dim = observations.shape

    # model input: (obs without tracking error) + pump + tracking error
    model_in_dim = (obs_dim - dim_err) + 1 + dim_err
    model_inputs = np.empty((B, model_in_dim), dtype=observations.dtype)

    # layout params
    tail = dim_err + 2     # [state0, pump, tracking_error...]
    shift = 2              # how many dims per timestep in the *history* block (adjust if needed)
    idx_state0 = -(dim_err + 2)
    idx_pump   = -(dim_err + 1)
    head_end   = -tail     # history block ends here (exclusive)

    for t in range(H):
        err = observations[:, -dim_err:]
        state_wo_err = observations[:, :-dim_err]

        actions = rl_agent.get_action(observations, mode='train').squeeze()

        pump = np.asarray([rl_agent.action_mapper.map(a) for a in actions], dtype=observations.dtype)


        if inter_mode == 'residual':
            priors = np.asarray([safe_agent.get_action(e) for e in err], dtype=observations.dtype).reshape(-1)
            pump = np.clip(pump + priors, 0, rl_agent.action_mapper.pump_max)
        elif inter_mode != 'standard':
            raise NotImplementedError

        # build model_inputs: [state_wo_err | pump | err]
        sdim = state_wo_err.shape[1]
        model_inputs[:, :sdim] = state_wo_err
        model_inputs[:, sdim] = pump
        model_inputs[:, sdim + 1:] = err

        # analytic model input is actual state
        ana_states = err + env.model_based_equilibrium  # (B, dim_err) only if dim_err == state_dim
        ana_pred = np.empty_like(ana_states)

        for i in range(B):
            ana_pred[i] = ana_model.step(ana_states[i], float(pump[i]))

        # model predicts residual/delta -> add ana_pred
        next_states = dynamic_model.predict(model_inputs, mode='test') + ana_pred
        next_err = next_states - env.model_based_equilibrium

        rewards = np.asarray([custom_reward(None, state=x) for x in next_states[:, 0]], dtype=observations.dtype)
        done = np.asarray([termination_fuc(x) for x in next_states[:, 0]], dtype=bool)

        # ---- shift + append ----
        next_observation = observations.copy()

        # shift history block left by one step (drop oldest shift-dims)
        # [0 : head_end-shift] <- [shift : head_end]
        if head_end - shift > 0:  # guard in case no history
            next_observation[:, :head_end - shift] = observations[:, shift:head_end]

        # append newest tuple into tail block
        next_observation[:, idx_state0] = next_states[:, 0]
        next_observation[:, idx_pump]   = pump
        next_observation[:, -dim_err:]  = next_err

        # reset terminated samples (choose one behavior)
        if np.any(done):
            next_observation[done] = observations[done]

        imag_experience = [observations, actions.reshape(-1, 1), rewards.reshape(-1, 1), next_observation, done.reshape(-1, 1)]
        observations = next_observation

        real_experience = replay_mem.sample(int(cfg.NeuralModelParams.batch_size * 0.75))

        mixed_experience = [np.concatenate([i_exp, r_exp], axis=0) for i_exp, r_exp in
                            zip(imag_experience, real_experience)]

        rl_agent_info = rl_agent.optimize(mixed_experience)
        log_info(writer, global_step, rl_agent_info, 'mb-optimization', period=1)

def train(rl_agent, safe_agent, env, writer, cfg, dynamic_model, ana_model, inter_mode='standard'):
    training_info = {}
    global_step = 0
    replay_mem = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    dataset = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)

    progress = tqdm(total=cfg.AgentParams.total_training_steps)
    evaluate_flag = False
    model_based_train_flag = False
    ep = 0
    accumulated_term = 0

    while global_step < cfg.AgentParams.total_training_steps:
        obs = env.reset()
        safe_agent.reset()

        episodic_return = []
        tracking_error = env.control_state - env.model_based_equilibrium
        obs_aug = np.append(obs, tracking_error)

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            if inter_mode == 'standard':
                nominal_action, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step(obs_aug, rl_agent, safe_agent, env, mode='train')
            elif inter_mode == 'residual':
                nominal_action, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step_residual(obs_aug, rl_agent, safe_agent, env, mode='train')
            else:
                raise NotImplementedError

            next_state = env.control_state
            next_tracking_error = env.get_tracking_error()
            next_obs_aug = np.append(next_obs, next_tracking_error)
            ana_prediction = ana_model.step(env.control_state, pump_action)

            # store data for RL agent training
            replay_mem.add([obs_aug, nominal_action, rewards, next_obs_aug, terminations])

            # collect data for neural dynamic model training
            input_x_model = obs.flatten().tolist() + [pump_action] + tracking_error.tolist()
            output_y_model = (next_state - ana_prediction).tolist()
            dataset.add([input_x_model, output_y_model])

            obs_aug = copy.deepcopy(next_obs_aug)
            tracking_error = copy.deepcopy(next_tracking_error)
            episodic_return.append(rewards)
            global_step += 1

            if replay_mem.get_size() > cfg.AgentParams.learning_starts:
                mini_batch = replay_mem.sample(cfg.AgentParams.batch_size)
                agent_info = rl_agent.optimize(mini_batch)
                log_info(writer, global_step, agent_info, 'agent', period=100)

                if dataset.get_size() > cfg.NeuralModelParams.learning_starts:
                    if global_step % cfg.NeuralModelParams.model_learning_period == 0:
                        # periodically train the neural dynamic model
                        for _ in range(cfg.NeuralModelParams.epochs):
                            mini_batch = dataset.sample(cfg.NeuralModelParams.batch_size)
                            model_info = dynamic_model.optimize(mini_batch)
                            log_info(writer, global_step, model_info, 'model_learning', period=100)

                    if global_step % cfg.NeuralModelParams.model_based_learning_period == 0:
                        model_based_train_flag = True

            if global_step % cfg.GymParams.TaskParams.evaluation_period == 0:
                evaluate_flag = True

            if global_step % 50000 == 0:
                rl_agent.save_weights(cfg.JobParams.output_path + '/agent_model/')

            if terminations:
                accumulated_term += 1
                break

        ep += 1

        if evaluate_flag:
            evaluate(rl_agent, safe_agent, env, writer, cfg, global_step, ep, inter_mode)
            model_evaluation(env, rl_agent, safe_agent, dynamic_model, ana_model, cfg, writer, global_step, inter_mode)
            evaluate_flag = False

        if model_based_train_flag:
            model_based_rl_train(replay_mem, cfg, rl_agent, safe_agent, env, dynamic_model, ana_model, writer, global_step, inter_mode)
            model_based_train_flag = False

        safe_intervention_rate = safe_agent.trigger_time / len(episodic_return)
        training_info['episodic_return'] = sum(episodic_return)
        training_info['episodic_length'] = len(episodic_return)
        training_info['episodic_ave_return'] = np.mean(episodic_return)
        training_info['acc_termination'] = accumulated_term
        training_info['trigger_rate'] = safe_intervention_rate

        if cfg.GymParams.TaskParams.self_paced_exploration:
            safe_agent.update_level(safe_intervention_rate)
            training_info['safety_level'] = safe_agent.safety_level

        log_info(writer, global_step, training_info, 'training', period=1)  # step-wise logging
        log_info(writer, ep, training_info, 'training_ep', period=1)  # episodic logging

        progress.update(training_info['episodic_length'])
        progress.set_description(f"Step: {global_step}, Return: {training_info['episodic_return']:.2f}")


def model_evaluation(env, rl_agent, safe_agent, neural_dynamic_model, ana_model, cfg, writer, global_steps, inter_mode='standard'):

    error_list = []
    relative_error = []
    eval_buffer = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    eval_steps = 0
    all_returns = []

    while eval_steps < cfg.NeuralModelParams.n_steps_to_eval:

        obs = env.reset()
        safe_agent.reset()

        episodic_return = []

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            tracking_error = env.get_tracking_error()
            obs_aug = np.append(obs, tracking_error)

            if inter_mode == 'standard':
                nominal_action, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step(obs_aug, rl_agent, safe_agent, env, mode='test')
            elif inter_mode == 'residual':
                nominal_action, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step_residual(obs_aug, rl_agent, safe_agent, env, mode='test')
            else:
                raise NotImplementedError

            ana_prediction = ana_model.step(env.control_state, pump_action)
            state_next = env.control_state
            input_x = obs.flatten().tolist() + [pump_action] + tracking_error.tolist()  # historical obs + action + tracking error
            output_y = state_next.tolist()

            eval_buffer.add([input_x, output_y, ana_prediction])

            episodic_return.append(rewards)
            obs = copy.deepcopy(next_obs)
            eval_steps += 1

            if terminations:
                break

        all_returns.append(sum(episodic_return))

    # point-wise evaluation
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
        safe_agent.reset()

        tracking_error = env.get_tracking_error()

        model_obs = copy.deepcopy(obs.flatten().tolist())
        model_tracking_error = copy.deepcopy(tracking_error)
        prediction_error_seg = []

        for _ in range(cfg.NeuralModelParams.model_rollout_horizon):

            # advance real env
            tracking_error = env.get_tracking_error()
            obs_aug = np.append(obs, tracking_error)
            current_state = copy.deepcopy(env.control_state)
            # advance real env
            if inter_mode == 'standard':
                _, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step(obs_aug, rl_agent, safe_agent, env, mode='test')

            elif inter_mode == 'residual':
                _, pump_action, next_obs, rewards, terminations, infos \
                    = interaction_step_residual(obs_aug, rl_agent, safe_agent, env, mode='test')
            else:
                raise NotImplementedError

            ana_prediction = ana_model.step(current_state, pump_action)

            # advance model env
            if inter_mode == 'standard':
                model_action = rl_agent.get_action(np.append(model_obs, model_tracking_error)).squeeze()
                model_action_mapped = rl_agent.action_mapper.map(model_action)
            elif inter_mode == 'residual':
                safe_action = safe_agent.get_action(model_tracking_error).squeeze()
                rl_action = rl_agent.get_action(np.append(model_obs, model_tracking_error)).squeeze()
                rl_action_mapped = rl_agent.action_mapper.map(rl_action)
                model_action_mapped = np.clip(rl_action_mapped + safe_action, 0,
                                              rl_agent.action_mapper.pump_max)
            else:
                raise NotImplementedError

            model_input = np.concatenate([model_obs, [model_action_mapped], model_tracking_error])
            model_input = np.array(model_input).reshape(1, -1)
            model_prediction = neural_dynamic_model.predict(model_input, "test")
            model_prediction += ana_prediction

            prediction_error = model_prediction - env.control_state
            prediction_error_seg.append(np.linalg.norm(prediction_error))

            model_tracking_error = model_prediction - env.model_based_equilibrium
            new_obs = [model_prediction[0], model_action_mapped]
            # update observation use predicted one
            model_obs = np.append(model_obs, new_obs)[2:] # discard the oldest observation

            if terminations:
                break

        prediction_error_all_seg.append(np.sum(prediction_error_seg))
        n_traj_seg += 1

    writer.add_scalar("model_evaluation/mean_horizon_error", np.mean(prediction_error_all_seg), global_steps)
    writer.add_scalar("model_evaluation/sum_horizon_error", np.mean(prediction_error_all_seg), global_steps)









