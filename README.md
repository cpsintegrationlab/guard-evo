# Guard-Evo
![Tensorflow](https://img.shields.io/badge/Tensorflow-2.14-orange?logo=tensorflow)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Linux](https://img.shields.io/badge/Linux-24.04-yellow?logo=linux)
## Overview

This repository contains the code for  Guard-Evo, a
safety-aware online RL framework for Type~1 Diabetes management. Guard-Evo
first meta-trains a data-driven prior policy using randomized simulations based
on the Bergman Minimal Model, then adapts the policy online to patient-specific
dynamics. To reduce unsafe interactions during adaptation, a Simplex-style
safety guard monitors the adaptive policy and invokes a model-based backup
controller synthesized from a linearized Bergman Minimal Model through an
LMI-based optimization problem.


[//]: # (  <p align="center">)

[//]: # (  <p align="center">)

[//]: # (  <img src="frame.png" alt="Logo" width="90%"><br />)

[//]: # (  </p>)


## Set up
### Environment
This project is using the following settings:
- Ubuntu: 24.04 / 22.04
- python: > 3.9 


### Create a virtual environment
```shell
  conda create -n evo python==3.11
  conda activate evo
```

### Package in python
```shell
pip install -r requirement.txt
```

### install simglucose environment

Please follow the instructions provided in the original simglucose code base at: 
https://github.com/jxx123/simglucose

## Run

### Test envs
```shell
  python job/env_test/test_env_simglucose.py
```

```shell
  python job/env_test/test_env_glucose.py
```

## Reproduce  the results
All scripts to reproduce the results in the paper are included in job/script. One can start any job by following the example below:

```shell
   bash job/script/simglucos.sh
```


[//]: # ()
[//]: # ()
[//]: # (### Generate configuration files)

[//]: # (Generate configuration file. You need to define your default job configurations by importing configurations from your job script.  )

[//]: # (```shell )

[//]: # (python job/generate_config.py)

[//]: # (```)

[//]: # ()
[//]: # (### Start a job)

[//]: # (Start a job with a specified configuration file and overriding parameter)

[//]: # (```shell)

[//]: # (python job/ddpg_cart_pole.py JobParams.job_name=ddpg_cart_pole)

[//]: # (```)

[//]: # ()
[//]: # (We are using hydra to manager the configurations, you can run any job with --help to get more information )

[//]: # (```shell)

[//]: # (python job/ddpg_cart_pole.py --help)

[//]: # (```)

[//]: # ()
[//]: # (### Monitor the training progress using tensorboard)

[//]: # (```shell)

[//]: # (tensorboard --logdir ./outputs/{FOLDER_NAME})

[//]: # (```)