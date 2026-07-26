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
    "self_paced_safe_residual_model_based_residual_rl",
    # "self_paced_safe_residual_model_based_meta_rl",
    "sp_safe_residual",
    # "sp_safe_meta",
    "safe_residual_model_based_residual_rl",
    # "safe_residual_model_based_meta_rl",
    "safe_residual",
    # "safe_meta",
    "residual",
    # "data_driven_con",
    # "sac",
    # "model_based_meta",
    # "data_driven_meta",
]

plot_config = {
    "smooth_span": 100,
    # larger span for larger smoothing

    "algo_labels": {"model_learning_gau": "Gaussian",
                    "model_learning_mse": "Mse",
                    "residual_model_learning_gau": "Residual Gaussian",
                    "residual_model_learning_mse": "Residual Mse",
                    "safe_residual_model_based_meta_rl": "Safe IR Meta-RL",
                    "safe_residual_model_based_residual_rl": "Safe IR Residual-RL",
                    "sac": "SAC",
                    "model_based_meta": "MB Prior",
                    "data_driven_meta": "DD Prior",
                    "data_driven_con": "Meta-RL",
                    "residual": "Residual-RL",
                    "safe_meta": "Safe Meta-RL",
                    "safe_residual": "Safe Residual-RL",
                    "self_paced_safe_residual_model_based_meta_rl": "SP Safe IR Meta-RL",
                    "self_paced_safe_residual_model_based_residual_rl": "SP Safe IR Residual-RL",
                    "sp_safe_meta": "SP Safe Meta-RL",
                    "sp_safe_residual": "SP Safe Residual-RL"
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
sns.set_style('whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(11, 6))

for figure_name, data_tag, plot_name in zip(figure_name_list, plot_list, plot_name_list):



    for m, algo in enumerate(algorithm_list):
        df_list = []
        algo_label = plot_config["algo_labels"][algo]
        max_steps = plot_config["max_steps"]
        span = plot_config["smooth_span"]
        n_grid = plot_config["n_grid"]
        data_horizon = np.linspace(0, max_steps, n_grid)

        for j, case in enumerate(case_study_list):

            case_info = data_info[case]
            num_plot_algo = 0
            data_list = case_info[algo]

            try:
                for data_name in data_list:
                    data_path = os.path.join("parsed_data", case, algo, data_name + ".csv")
                    df = pd.read_csv(data_path)
                    filtered_df = df[df["tag"] == data_tag]
                    average_df = pd.DataFrame({"value": filtered_df["value"]})
                    average_df = average_df.apply(lambda x: x.ewm( span=span).mean())
                    # first smooth the data using exponential weighted moving average
                    data = np.interp(data_horizon, filtered_df["step"], average_df["value"])
                    inter_data_frame = pd.DataFrame({"value": data})
                    df_list.append(inter_data_frame)
            except:
                continue

        if len(df_list) == 0:
            continue

        if figure_name == "expected_return_all":

            data = {f"col_from_df{i + 1}": df_list[i]["value"] for i in range(len(df_list))}
            data_frame = pd.DataFrame(data)
            row_mean = data_frame.mean(axis=1)
            row_std = data_frame.std(axis=1)

            row_std_error = row_std / np.sqrt(len(data_frame.columns))
            data_frame['Steps'] = data_horizon
            data_frame['Mean'] = row_mean
            data_frame['Std'] = row_std
            data_frame['Std Error'] = row_std_error
            data_frame['Mean-Std-error'] = row_mean - row_std_error
            data_frame['Mean+Std-error'] = row_mean + row_std_error
            color = sns.color_palette()[m]
            # color = sns.color_palette("tab20", 13)[m]

            line_plot = sns.lineplot(x='Steps', y='Mean', data=data_frame, ax=axes[0], label=algo_label,
                                     legend=False, color=color, linewidth=2.5)
            axes[0].fill_between(data_frame['Steps'], data_frame['Mean-Std-error'],
                                           data_frame['Mean+Std-error'],
                                           alpha=0.2, color=color)
            axes[0].set_xlabel("Interaction Steps", fontsize=20)
            axes[0].set_ylabel(plot_config["y_labels"][data_tag], fontsize=20 )
            axes[0].set_title("Episodic Return", fontsize=18, fontweight="bold")
            axes[0].tick_params(labelsize=13)
            axes[0].set_xlim([0, max_steps])
            axes[0].set_ylim([300, 420])
        else:
            if algo == "model_based_meta" or algo == "data_driven_meta":
                continue
            data = {f"col_from_df{i + 1}": df_list[i]["value"] for i in range(len(df_list))}
            data_frame = pd.DataFrame(data)
            # print(data_frame.mean(axis=1))
            row_mean = data_frame.mean(axis=1).values[-1]
            row_std = data_frame.std(axis=1).values[-1]
            row_std_error = row_std / np.sqrt(len(data_frame.columns))

            color = sns.color_palette()[m]
            # color = sns.color_palette("tab20", 13)[m]
            axes[1].errorbar(
                [m], row_mean, yerr=row_std_error, fmt='o', color=color,
                capsize=7, markersize=9, elinewidth=3, label=algo_label
            )
            axes[1].set_xlabel("Methods", fontsize=20)
            axes[1].set_ylabel(plot_config["y_labels"][data_tag], fontsize=20, )
            axes[1].set_title("Safety Violations", fontsize=18, fontweight="bold")
            axes[1].tick_params(labelsize=13)
            axes[1].set_xticks(np.array(range(num_plot_algo)), np.array(range(num_plot_algo)) + 1)
        try:
            y_lims = plot_config["y_limits"][data_tag]
            axes[0].set_ylim([y_lims[0], y_lims[1]])
        except:
            pass

    num_methods = len(algorithm_list)
    plt.tight_layout()

    # leg = axes[0, 0].legend(loc="lower center",  bbox_to_anchor=(2.5, -1.70), fancybox=True, shadow=True, ncol=num_methods, fontsize=18)

    handles, labels = axes[0].get_legend_handles_labels()

    # filtered = [(h, l) for h, l in zip(handles, labels) if l != plot_config["algo_labels"]["model_based"]]
    filtered = [(h, l) for h, l in zip(handles, labels)]

    # Unzip into separate listsaxes.flatten()[-1]
    handles_to_show, labels_to_show = zip(*filtered)

    leg = fig.legend(handles_to_show, labels_to_show,
               loc="lower center", bbox_to_anchor=(0.5, -0.0),
               ncol=3, fontsize=19, frameon=True, fancybox=True, shadow=True)

    fig.subplots_adjust(bottom=0.32, wspace=0.35)

    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # plt.subplots_adjust(bottom=0.35)

plt.savefig(f"residual_evo.pdf", dpi=300)
