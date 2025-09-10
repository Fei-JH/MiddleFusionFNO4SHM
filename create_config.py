# -*- coding: utf-8 -*-
"""
Created on Fri Jun 21 17:46:00 2024 (JST)

Author: Jinghao FEI
"""


import yaml
import os
from datetime import datetime
from utilities.config_util import check_config_file, save_config_to_yaml

# Configuration parameters
recorded_name = "JSCE2025"
model_name = "EFFNO_simple"

# Data parameters
data = "Beam01_MaxAbs"
subset = "Beam01_T5000"
validset = "Beam01_V500"
if not subset:
    subset = data

# Loss and evaluation parameters
losses = [["LpLoss", 1, [1, 1, 0, 0, 1, 1, 0, 0]]]
evaluations = [
    ["R2", [1, 1, 0, 0, 1, 1, 0, 0]],
    ["MAE", [1, 1, 0, 0, 1, 1, 0, 0]],
]

# Training parameters
epochs = 170
batch_size = 16
in_chan = 4  # Input channels
out_chan = 1  # Output channels
learning_rate = 0.001
weight_decay = 0.01

# Scheduler parameters
scheduler = {
    "scheduler": "ExpLRScheduler",
    "warmup_epochs": 20,
    "decay_rate": 0.9798,
    "initial_ratio": 0,
}

# Model parameters
model = {
    "model": model_name,
    "modes": 16,
    "width": 128,
    "embed_dim": 128,
    "F_layers": 3,
    "itplen": 541,
    "freq_in_len": 1,
}

# Project parameters
tasktype = "DD"  # "DD" for data-driven; "PI" for physics-informed
randomseed = 114514


"""!!! do not change below this line !!!"""
# Configuration dictionary
config = {
    "project": {
        "tasktype": tasktype,
        "recorded_name": recorded_name,
    },
    "data": {
        "data": data,
        "subset": subset,
        "validset": validset,
    },
    "loss": {
        "losses": losses,
        "evaluations": evaluations,
    },
    "train": {
        "epochs": epochs,
        "batch_size": batch_size,
        "in_channels": in_chan,
        "out_channels": out_chan,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
    },
    "scheduler": scheduler,
    "model": model,
    "randomseed": randomseed,
}

# List of model classes to iterate over
model_classes = [
    "EFFNO_simple",
    "EFFNO_concat",
]

# Iterate over model classes and generate configurations
for model_class in model_classes:
    config["model"]["model"] = model_class
    model_name = model_class

    # Generate case name and timestamp
    current_time = datetime.now()
    gentime = current_time.strftime('%y%m%d-%H%M%S')
    config_dir = "./configs"

    # Check if configuration file already exists
    exist, case_name = check_config_file(config_dir, config, model_name, subset, tasktype, gentime)
    if exist:
        continue

    # Update project and path parameters
    project_name = f"{model_name}-{data}"
    config["project"]["project"] = project_name
    config["project"]["case"] = case_name[:-5]

    results_dir = os.path.join("./results", project_name)
    results_path = os.path.join(results_dir, case_name[:-5])
    os.makedirs(results_path, exist_ok=True)

    config_path = os.path.join(config_dir, case_name)
    config["paths"] = {
        "config_path": config_path,
        "results_path": results_path,
    }

    # Save configuration to YAML file
    save_config_to_yaml(config, config_path)
