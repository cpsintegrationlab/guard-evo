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

algorithm_pair_list  = [
    ["residual", "data_driven_con"],
    ["safe_residual", "safe_meta"],
    ["safe_residual_model_based_residual_rl", "safe_residual_model_based_meta_rl"],
    ["sp_safe_residual", "sp_safe_meta"],
    ["self_paced_safe_residual_model_based_residual_rl", "self_paced_safe_residual_model_based_meta_rl"],
]

save_name_list = ["vanilla", "safe", "safe_mb", "sp_safe", "sp_safe_mb"]

for algorithm_list, save_name in zip(algorithm_pair_list, save_name_list):
    figure_name_list = ["expected_return_all"]
    plot_list = ["eval/episodic_return"]
    plot_name_list = ["episodic_return"]

    sns.set_style('whitegrid')

    fig, axes = plt.subplots(figsize=(5, 4))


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

            line_plot = sns.lineplot(x='Steps', y='Mean', data=data_frame, ax=axes, label=algo_label,
                                     legend=True, color=color, linewidth=2.5)
            axes.fill_between(data_frame['Steps'], data_frame['Mean-Std-error'],
                                           data_frame['Mean+Std-error'],
                                           alpha=0.2, color=color)
            axes.set_xlabel("Interaction Steps", fontsize=20)
            axes.set_ylabel(plot_config["y_labels"][data_tag], fontsize=20 )
            axes.set_title("Episodic Return", fontsize=18, fontweight="bold")
            axes.tick_params(labelsize=13)
            axes.set_xlim([0, max_steps])
            axes.set_ylim([250, 450])
            axes.legend(loc="lower right", fancybox=True, shadow=True,
                              ncol=1, fontsize=15)

        num_methods = len(algorithm_list)
        plt.tight_layout()

        # leg = axes[0, 0].legend(loc="lower center",  bbox_to_anchor=(2.5, -1.70), fancybox=True, shadow=True, ncol=num_methods, fontsize=18)

        # handles, labels = axes.get_legend_handles_labels()

        # filtered = [(h, l) for h, l in zip(handles, labels) if l != plot_config["algo_labels"]["model_based"]]
        # filtered = [(h, l) for h, l in zip(handles, labels)]

        # Unzip into separate listsaxes.flatten()[-1]
        # handles_to_show, labels_to_show = zip(*filtered)
        #
        # leg = fig.legend(handles_to_show, labels_to_show,
        #            loc="lower center", bbox_to_anchor=(0.51, -0.01),
        #            ncol=2, fontsize=20, frameon=True, fancybox=True, shadow=True)

        # fig.subplots_adjust(bottom=0.32, wspace=0.35)

        # for line in leg.get_lines():
        #     line.set_linewidth(4.0)
        # plt.subplots_adjust(bottom=0.35)

    plt.savefig(f"{save_name}.pdf", dpi=300)
    plt.close()
