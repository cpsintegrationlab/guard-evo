# this script is used to plot the results from multiple case studies and algorithms using subplots

import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

with open("parsed_data/data_info.json") as f:
    data_info = json.load(f)

# here we include all the case studies and algorithms we want to plot
# case_study_list = ["simglucose_0", "simglucose_1", "simglucose_2", "simglucose_3",
#                    "simglucose_4", "simglucose_5", "simglucose_6", "simglucose_7",
#                    "simglucose_8", "simglucose_9"]

case_study_list = [
    "simglucose_0",
    "simglucose_1",
    "simglucose_2",
    "simglucose_3",
    "simglucose_4",
    "simglucose_5",
    "simglucose_6",
    "simglucose_7",
    "simglucose_8",
    "simglucose_9",
]

algorithm_list = [
    # "model_learning_gau",
    # "model_learning_mse",
    # "residual_model_learning_gau",
    # "residual_model_learning_mse",
    "data_driven_meta",
    "model_based_meta",
    "sac",
    "data_driven_con",
    "residual",
    "safe_meta",
    "safe_residual",
    "safe_residual_model_based_meta_rl",
    "safe_residual_model_based_residual_rl",
    "sp_safe_meta",
    "sp_safe_residual",
    "self_paced_safe_residual_model_based_meta_rl",
    "self_paced_safe_residual_model_based_residual_rl",
]

plot_config = {
    "smooth_span": 10,
    # larger span for larger smoothing

    "algo_labels": {"model_learning_gau": "Gaussian",
                    "model_learning_mse": "Mse",
                    "residual_model_learning_gau": "Residual Gaussian",
                    "residual_model_learning_mse": "Residual Mse",
                    "safe_residual_model_based_meta_rl": "Safe MB-Meta RL",
                    "safe_residual_model_based_residual_rl": "Safe MB-Residual RL",
                    "sac": "SAC",
                    "model_based_meta": "MB Prior",
                    "data_driven_meta": "DD Prior",
                    "data_driven_con": "MetaRL",
                    "residual": "Residual RL",
                    "safe_meta": "Safe MetaRL",
                    "safe_residual": "Safe Residual",
                    "self_paced_safe_residual_model_based_meta_rl": "SP Safe MB-Meta RL",
                    "self_paced_safe_residual_model_based_residual_rl": "SP Safe MB-Residual RL",
                    "sp_safe_meta": "SP Safe MetaRL",
                    "sp_safe_residual": "SP Safe Residual"
                    },

    "env_labels": {
        "simglucose_0": "Simglucose (0)",
        "simglucose_1": "Simglucose (1)",
        "simglucose_2": "Simglucose (2)",
        "simglucose_3": "Simglucose (3)",
        "simglucose_4": "Simglucose (4)",
        "simglucose_5": "Simglucose (5)",
        "simglucose_6": "Simglucose (6)",
        "simglucose_7": "Simglucose (7)",
        "simglucose_8": "Simglucose (8)",
        "simglucose_9": "Simglucose (9)",
    },

    "y_labels": {
        "eval/episodic_return": "Episodic Return",
        "training/acc_termination": "Total Violations",
        "eval_ep/episodic_return": "Episodic Return",
        "training_ep/acc_termination": "Total Violations"
    },

    "y_limits": {
        "model_evaluation/mean_horizon_error": [0, 30],
        "model_evaluation/mean_error": [0, 30]
    },

    "max_steps": 200000,
    "n_grid": 100,

    # "max_steps": 500,
    # "n_grid": 50,
    "text_loc": [340, 50]
}

figure_name_list = ["expected_return_all", "safety_violation_all"]
plot_list = ["eval/episodic_return", "training/acc_termination"]
# plot_list = ["eval_ep/episodic_return", "training_ep/acc_termination"]
plot_name_list = ["episodic_return", "total violations"]
#
#
# for figure_name, data_tag, plot_name in zip(figure_name_list, plot_list, plot_name_list):
#
#     sns.set_style('whitegrid')
#
#     for m, algo in enumerate(algorithm_list):
#
#         df_list = []
#         algo_label = plot_config["algo_labels"][algo]
#         max_steps = plot_config["max_steps"]
#         span = plot_config["smooth_span"]
#         n_grid = plot_config["n_grid"]
#         data_horizon = np.linspace(0, max_steps, n_grid)
#
#         for j, case in enumerate(case_study_list):
#
#             case_info = data_info[case]
#             num_plot_algo = 0
#             data_list = case_info[algo]
#
#             try:
#                 for data_name in data_list:
#                     data_path = os.path.join("parsed_data", case, algo, data_name + ".csv")
#                     df = pd.read_csv(data_path)
#                     filtered_df = df[df["tag"] == data_tag]
#                     average_df = pd.DataFrame({"value": filtered_df["value"]})
#                     average_df = average_df.apply(lambda x: x.ewm( span=span).mean())
#                     # first smooth the data using exponential weighted moving average
#                     data = np.interp(data_horizon, filtered_df["step"], average_df["value"])
#                     inter_data_frame = pd.DataFrame({"value": data})
#                     df_list.append(inter_data_frame)
#             except:
#                 continue
#
#         if len(df_list) == 0:
#             continue
#
#         if figure_name == "expected_return_all":
#
#             data = {f"col_from_df{i + 1}": df_list[i]["value"] for i in range(len(df_list))}
#             data_frame = pd.DataFrame(data)
#             row_mean = data_frame.mean(axis=1)
#             row_std = data_frame.std(axis=1)
#
#             row_std_error = row_std / np.sqrt(len(data_frame.columns))
#             data_frame['Steps'] = data_horizon
#             data_frame['Mean'] = row_mean
#             data_frame['Std'] = row_std
#             data_frame['Std Error'] = row_std_error
#             data_frame['Mean-Std-error'] = row_mean - row_std_error
#             data_frame['Mean+Std-error'] = row_mean + row_std_error
#
#         else:
#             data = {f"col_from_df{i + 1}": df_list[i]["value"] for i in range(len(df_list))}
#             data_frame = pd.DataFrame(data)
#             row_mean = data_frame.mean(axis=1).values[-1]
#             row_std = data_frame.std(axis=1).values[-1]
#             row_std_error = row_std / np.sqrt(len(data_frame.columns))
#             color = sns.color_palette("tab20", 13)[m]


def fmt_pm(mu, sd, decimals=1):
    return f"{mu:.{decimals}f}$\\pm${sd:.{decimals}f}"

def safe_mean_std(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None, None
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if x.size >= 2 else 0.0
    return mu, sd

def avg_across_patients(patient_means):
    """Avg column = mean ± std across patient means (reviewer-friendly)."""
    pm = np.asarray([m for m in patient_means if m is not None], dtype=float)
    if pm.size == 0:
        return None, None
    mu = float(np.mean(pm))
    sd = float(np.std(pm, ddof=1)) if pm.size >= 2 else 0.0
    return mu, sd

for figure_name, data_tag, plot_name in zip(figure_name_list, plot_list, plot_name_list):
    print("=========================================================================")
    for m, algo in enumerate(algorithm_list):

        algo_label = plot_config["algo_labels"][algo]
        max_steps = plot_config["max_steps"]
        span = plot_config["smooth_span"]
        n_grid = plot_config["n_grid"]
        data_horizon = np.linspace(0, max_steps, n_grid)

        # Collect per-patient stats: {case: (mu, sd)}
        case_stats = {}

        for j, case in enumerate(case_study_list):

            case_info = data_info[case]
            data_list = case_info.get(algo, [])

            run_final_values = []

            for data_name in data_list:
                data_path = os.path.join("parsed_data", case, algo, data_name + ".csv")
                if not os.path.exists(data_path):
                    continue

                df = pd.read_csv(data_path)
                filtered_df = df[df["tag"] == data_tag]
                if filtered_df.empty:
                    continue

                # Smooth
                average_df = pd.DataFrame({"value": filtered_df["value"]})
                average_df = average_df.apply(lambda x: x.ewm(span=span).mean())

                # Interp on shared horizon, then take final point
                data = np.interp(data_horizon, filtered_df["step"], average_df["value"])

                if plot_name ==  "episodic_return":
                    run_final_values.append(float(data[-15]))  # last point may be noisy, take average over last 15 data_point
                else:
                    run_final_values.append(float(data[-1]))

            mu, sd = safe_mean_std(run_final_values)
            case_stats[case] = (mu, sd)

        # ---- Build LaTeX row (P1..P10 + Avg), ONLY row content ----
        # Assumes case_study_list order corresponds to P1..P10.
        patient_cells = []
        patient_means_for_avg = []

        for case in case_study_list:
            mu, sd = case_stats.get(case, (None, None))
            if mu is None:
                patient_cells.append("--$\\pm$--")
            else:
                patient_cells.append(fmt_pm(mu, sd, decimals=1))
                patient_means_for_avg.append(mu)

        avg_mu, avg_sd = avg_across_patients(patient_means_for_avg)
        avg_cell = "--$\\pm$--" if avg_mu is None else fmt_pm(avg_mu, avg_sd, decimals=1)

        latex_row = algo_label + " & " + " & ".join(patient_cells) + " & " + avg_cell + r" \\"
        print(latex_row)
