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
                   "residual_model_learning_gau",
                   "residual_model_learning_mse",
                    "model_learning_gau",
                    "model_learning_mse",
                   # "safe_residual_model_based_meta_rl",
                   # "safe_residual_model_based_residual_rl",
                   # "sac",
                   # "model_based_meta",
                   # "data_driven_meta",
                   # "data_driven_con",
                   # "residual",
                   # "safe_meta",
                   # "safe_residual"
                ]

plot_config = {
               "smooth_span": 5,
               # larger span for larger smoothing

               "algo_labels": {"model_learning_gau": "Gaussian",
                               "model_learning_mse": "Mse",
                               "residual_model_learning_gau": "Residual Gaussian",
                               "residual_model_learning_mse": "Residual Mse"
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
                            "model_evaluation/mean_horizon_error": "Horizon-wise Ave Error",
                            "model_evaluation/mean_error": "Step-wise Ave Error"
                          },

               "y_limits": {
                            "model_evaluation/mean_horizon_error": [10, 1000],
                            "model_evaluation/mean_error": [0, 800]
                            },

               "max_steps": 100000,
               "n_grid": 200,
               "text_loc": [340, 50]

}

figure_name_list = ["horizon_error_individual", "step_error_individual"]
plot_list = ["model_evaluation/mean_horizon_error", "model_evaluation/mean_error"]
plot_name_list = ["horizon error", "step error"]

for figure_name, data_tag, plot_name in zip(figure_name_list, plot_list, plot_name_list):

    sns.set_style('whitegrid')

    fig, axes = plt.subplots(4, 3, figsize=(14, 15))

    for j, case in enumerate(case_study_list):
        span = plot_config["smooth_span"]
        case_info = data_info[case]
        max_steps = plot_config["max_steps"]
        n_grid = plot_config["n_grid"]
        data_horizon = np.linspace(0, max_steps, n_grid)
        for m, algo in enumerate(algorithm_list):
            data_list = case_info[algo]
            df_list = []
            algo_label = plot_config["algo_labels"][algo]

            for data_name in data_list:
                data_path = os.path.join("parsed_data", case, algo, data_name+".csv")
                df = pd.read_csv(data_path)

                filtered_df = df[df["tag"] == data_tag]
                average_df = pd.DataFrame({"value":filtered_df["value"]})
                average_df = average_df.apply(lambda x: x.ewm(span=span).mean())  # first smooth the data using exponential weighted moving average
                data = np.interp(data_horizon, filtered_df["step"], average_df["value"])
                inter_data_frame = pd.DataFrame({"value": data})
                df_list.append(inter_data_frame)

            if len(df_list) == 0:
                continue

            data = {f"col_from_df{i + 1}": df_list[i]["value"] for i in range(len(df_list))}
            data_frame = pd.DataFrame(data)

            if plot_name == "horizon error":
                data_frame *= 10.0  # 10 is the average horizon length, here we get the sum error over the horizon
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
            line_plot = sns.lineplot(x='Steps', y='Mean', data=data_frame, ax=axes.flatten()[j], label=algo_label,
                                     legend=False, color=color, linewidth=2)
            axes.flatten()[j].fill_between(data_frame['Steps'], data_frame['Mean-Std-error'], data_frame['Mean+Std-error'],
                                    alpha=0.2, color=color)

            axes.flatten()[j].set_xlabel("Interaction Steps", fontsize=17)
            axes.flatten()[j].set_ylabel(plot_config["y_labels"][data_tag], fontsize=17)
            axes.flatten()[j].set_title(plot_config["env_labels"][case], fontsize=15, fontweight="bold")
            axes.flatten()[j].tick_params(labelsize=13)
            axes.flatten()[j].set_xlim([0, max_steps])

            try:
                y_lims = plot_config["y_limits"][data_tag]
                axes.flatten()[j].set_ylim([y_lims[0], y_lims[1]])
            except:
                pass

    num_methods = len(algorithm_list)
    plt.tight_layout()

    # leg = axes[0, 0].legend(loc="lower center",  bbox_to_anchor=(2.5, -1.70), fancybox=True, shadow=True, ncol=num_methods, fontsize=18)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # filtered = [(h, l) for h, l in zip(handles, labels) if l != plot_config["algo_labels"]["model_based"]]
    filtered = [(h, l) for h, l in zip(handles, labels)]

    # Unzip into separate listsaxes.flatten()[-1]
    handles_to_show, labels_to_show = zip(*filtered)
    leg = axes.flatten()[-3].legend(handles_to_show, labels_to_show, loc="lower center",  bbox_to_anchor=(2.5, 0.16),
                            fancybox=True, shadow=True, ncol=2, fontsize=20)

    axes.flatten()[-1].set_visible(False)
    axes.flatten()[-2].set_visible(False)
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # plt.subplots_adjust(bottom=0.15)
    plt.savefig(f"{figure_name}.pdf", dpi=300)
