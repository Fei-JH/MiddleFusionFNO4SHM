# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 15:28:00 2025 (JST)

@author: Jinghao FEI
"""
import os
import yaml
from datetime import datetime

#%%

def is_subset_dict(small, big):
    """
    Check if all keys and values in the dictionary 'small' are contained in the dictionary 'big'.
    For nested dictionaries, the check is performed recursively.
    """
    for key, value in small.items():
        if key not in big:
            return False
        if isinstance(value, dict) and isinstance(big[key], dict):
            if not is_subset_dict(value, big[key]):
                return False
        elif big[key] != value:
            return False
    return True


def check_config_file(config_dir, config, model_name, subset, tasktype, gentime):
    """
    Search for YAML configuration files in the specified directory whose filenames match the pattern:
        EXP{n}-{model_name}-{subset}-{tasktype}-{gentime}.yaml

    If a file is found where 'config' is a subset of the file's configuration, return its path.
    Otherwise, generate a new filename based on the number of existing matching files.

    Parameters:
        config_dir (str): Directory containing configuration YAML files.
        config (dict): The current configuration dictionary.
        model_name (str): Model name.
        subset (str): Subset identifier.
        tasktype (str): Task type.
        gentime (str): Timestamp string for the new file.

    Returns:
        tuple: (flag, relative_path)
            flag: 1 if an identical configuration file exists, 0 otherwise.
            relative_path: Path of the identical or newly constructed configuration file.
    """
    candidate_files = []
    identical_file = None

    # Iterate through all YAML files in the directory
    for fname in os.listdir(config_dir):
        if fname.endswith('.yaml') and f"{model_name}-{subset}-{tasktype}" in fname:
            candidate_files.append(fname)
            full_path = os.path.join(config_dir, fname)
            with open(full_path, 'r', encoding='utf-8') as f:
                file_config = yaml.safe_load(f)
            # Check if 'config' is a subset of the file's configuration
            if is_subset_dict(config, file_config):
                identical_file = fname
                break

    if identical_file:
        print(f"An identical configuration file already exists: {identical_file}")
        return 1, identical_file
    else:
        # Generate a new filename based on the number of matching files
        new_n = len(candidate_files) + 1
        new_fname = f"EXP{new_n}-{model_name}-{subset}-{tasktype}-{gentime}.yaml"
        return 0, new_fname


def save_config_to_yaml(config, config_path):
    """
    Save the configuration dictionary to a YAML file at the specified path.
    """
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"Configuration successfully saved to {config_path}")


def update_training_status(config, phase="start"):
    """
    Update the training status in the configuration dictionary, including training count and timestamps.

    Parameters:
        config (dict): Configuration dictionary, must include or initialize the "status" key.
        phase (str): Update type, "start" for training start, "end" for training end.

    Returns:
        dict: Updated configuration dictionary.
    """
    # Get current timestamp
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Initialize the "status" field if not present
    if "status" not in config:
        config["status"] = {
            "train_count": 0,
            "train_history": []
        }

    status_info = config["status"]

    if phase == "start":
        # Increment training count and add a new record with start time
        status_info["train_count"] += 1
        status_info["train_history"].append({
            "start_time": now,
            "end_time": None
        })
        print(f"Training started at {now}.")
    elif phase == "end":
        # Update the last training record with end time if it exists and is not finished
        if status_info["train_history"] and status_info["train_history"][-1]["end_time"] is None:
            status_info["train_history"][-1]["end_time"] = now
            print(f"Training ended at {now}.")
        else:
            print("Warning: No ongoing training session found to end.")
    else:
        print("Invalid phase specified. Use 'start' or 'end'.")

    return config
