# -*- coding: utf-8 -*-
"""
Created on Mon Mar  4 15:42:26 2024

@author:FEI JINGHAO
"""


import os
import numpy as np
import pandas as pd
import shutil
import importlib

from scipy.interpolate import CubicSpline
from scipy.interpolate import interp1d

import platform
import subprocess
import psutil

from datetime import datetime

import torch
import random

def create_folder_batches(workdir, foldername):
    """
    Create a folder with a timestamp and a given name in the specified working directory.
    If the folder already exists, append a suffix (e.g., (1), (2)) to ensure uniqueness.

    Parameters:
    - workdir (str): The base directory where the folder will be created.
    - foldername (str): The base name of the folder to be created, prefixed with a timestamp.

    Returns:
    - str: The path of the newly created folder.
    """
    # Get current date and time
    current_datetime = datetime.now()
    timestamp = current_datetime.strftime("%Y%m%d-%H%M")
    full_folder_name = f"{timestamp} {foldername}"
    new_folder_path = os.path.join(workdir, full_folder_name)
    suffix = 1

    # Ensure the folder name is unique
    while os.path.exists(new_folder_path):
        new_folder_path = os.path.join(workdir, f"{full_folder_name}({suffix})")
        suffix += 1

    # Create the folder
    os.makedirs(new_folder_path, exist_ok=True)
    return new_folder_path

def create_folder(workdir, foldername):
    """
    Create a folder in the specified working directory. If the folder already exists, do nothing.

    Parameters:
    - workdir (str): The base directory where the folder will be created.
    - foldername (str): The name of the folder to be created.

    Returns:
    - str: The path of the folder.
    """
    new_folder_path = os.path.join(workdir, foldername)

    if os.path.exists(new_folder_path):
        print(f"{foldername} already exists")
    else:
        os.makedirs(new_folder_path)

    return new_folder_path

def get_cpu_name_windows():
    """
    Retrieve the CPU name on Windows using PowerShell.

    Returns:
    - str: The CPU name, or "Unknown CPU" if retrieval fails.
    """
    try:
        result = subprocess.run(
            ["powershell", "-Command", "Get-WmiObject Win32_Processor | Format-Table Name -HideTableHeaders"],
            capture_output=True, text=True
        )
        lines = result.stdout.strip().splitlines()
        cpu_name = lines[0].strip() if lines else "Unknown CPU"
        return cpu_name
    except Exception as e:
        print(f"Error fetching CPU name: {e}")
        return "Error"

def get_cpu_info():
    """
    Retrieve detailed CPU information including name, core count, and usage.

    Returns:
    - dict: A dictionary containing CPU details.
    """
    cpu_logical_cores = psutil.cpu_count()
    cpu_physical_cores = psutil.cpu_count(logical=False)
    cpu_usage_percent = psutil.cpu_percent(interval=1)
    cpu_name = get_cpu_name_windows()
    return {
        "cpu_name": cpu_name,
        "cpu_logical_cores": cpu_logical_cores,
        "cpu_physical_cores": cpu_physical_cores,
        "cpu_usage_percent": cpu_usage_percent
    }

def get_gpu_info():
    """
    Retrieve GPU information using the `nvidia-smi` command.

    Returns:
    - dict: A dictionary containing GPU name and total memory in GB, or default values if retrieval fails.
    """
    try:
        nvidia_smi_output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=gpu_name,memory.total', '--format=csv,noheader,nounits']
        ).decode('utf-8')
        gpu_name, total_memory = nvidia_smi_output.strip().split('\n')[0].split(', ')
        return {"gpu_name": gpu_name, "total_memory_gb": int(total_memory) / 1024}
    except Exception as e:
        print(f"Error fetching GPU information: {e}")
        return {"gpu_name": None, "total_memory_gb": 0}

def get_ram_info():
    """
    Retrieve system RAM information.

    Returns:
    - dict: A dictionary containing total and available RAM in GB.
    """
    ram = psutil.virtual_memory()
    total_ram_gb = ram.total / (1024 ** 3)
    available_ram_gb = ram.available / (1024 ** 3)
    return {"total_ram_gb": total_ram_gb, "available_ram_gb": available_ram_gb}

def load_training_data(in_chan=5, out_chan=1, dataset_dir=r".\TRAINING DATASET", freq=False):
    """
    Load training data from the specified directory.

    Parameters:
    - in_chan (int): Number of input channels.
    - out_chan (int): Number of output channels.
    - dataset_dir (str): Directory containing the dataset.
    - freq (bool): Whether to load frequency data.

    Returns:
    - tuple: A tuple containing input data, output data, and frequency data (if applicable).
    """
    x_data = {}
    y_data = {}

    # Load input data
    for i in range(1, in_chan + 1):
        file_path = f"{dataset_dir}\\L_mode{i}.csv"
        df = pd.read_csv(file_path, header=None)
        x_data[f'x{i}_data'] = torch.tensor(df.values, dtype=torch.float32)

    # Load output data
    y_data_path = f"{dataset_dir}\\L_DMG.csv"
    df_y = pd.read_csv(y_data_path, header=None)
    y_data['y1_data'] = torch.tensor(df_y.values, dtype=torch.float32)
    if out_chan == 2:
        y_data_path_R = f"{dataset_dir}\\R_DMG.csv"
        df_y_R = pd.read_csv(y_data_path_R, header=None)
        y_data['y2_data'] = torch.tensor(df_y_R.values, dtype=torch.float32)

    # Load frequency data
    if freq:
        file_path_freq = f"{dataset_dir}\\FREQ.csv"
        df_freq = pd.read_csv(file_path_freq, header=None)
        freq_data = torch.tensor(df_freq.values, dtype=torch.float32)[:, :in_chan]
    else:
        freq_data = None

    return x_data, y_data, freq_data

def load_test_data(in_chan=5, side=1, freq=False, dataset_dir=r".\TRAINING DATASET"):
    """
    Load test data from the specified directory.

    Parameters:
    - in_chan (int): Number of input channels.
    - side (int): Side of the data (1 for left, 2 for both left and right).
    - freq (bool): Whether to load frequency data.
    - dataset_dir (str): Directory containing the dataset.

    Returns:
    - dict: A dictionary containing the test data.
    """
    x_data = {}

    # Load input data
    if in_chan == 2:
        channels = [1, 3]
    else:
        channels = list(range(1, in_chan + 1))

    for i in channels:
        if side == 1:
            file_path = f"{dataset_dir}\\L_mode{i}.csv"
            df = pd.read_csv(file_path, header=None)
            x_data[f'x{i}_data'] = torch.tensor(df.values, dtype=torch.float32)
        elif side == 2:
            for prefix in ('L', 'R'):
                file_path = f"{dataset_dir}\\{prefix}_mode{i}.csv"
                df = pd.read_csv(file_path, header=None)
                x_data[f'x{i}{1 if prefix == "L" else 2}_data'] = torch.tensor(df.values, dtype=torch.float32)

    return x_data

def nearest_neighbor(data, n_output):
    """
    Perform nearest neighbor resampling to adjust the sequence length.

    Parameters:
    - data (torch.Tensor): Input data tensor.
    - n_output (int): Target sequence length.

    Returns:
    - torch.Tensor: Resampled data tensor.
    """
    n_input = data.shape[1]
    indices = torch.linspace(0, n_input - 1, n_output).long()
    new_data = torch.index_select(data, 1, indices)
    return new_data

def linear(data, n_output):
    """
    Perform linear interpolation to adjust the sequence length.

    Parameters:
    - data (torch.Tensor): Input data tensor with shape [batch_size, seq_len, ...].
    - n_output (int): Target sequence length.

    Returns:
    - torch.Tensor: Interpolated data tensor.
    """
    batch_size, n_input, *rest_dims = data.shape
    if n_output == 1:
        return data[:, -1:, ...]

    scale_factor = (n_input - 1) / (n_output - 1)
    new_indices = torch.linspace(0, n_input - 1, n_output, device=data.device)
    lower_indices = new_indices.floor().long()
    upper_indices = torch.clamp(lower_indices + 1, max=n_input - 1)
    weight_upper = (new_indices - lower_indices.float()).to(data.dtype)
    weight_lower = 1.0 - weight_upper

    lower_data = torch.gather(data, 1, lower_indices.unsqueeze(-1).expand(-1, -1, *rest_dims))
    upper_data = torch.gather(data, 1, upper_indices.unsqueeze(-1).expand(-1, -1, *rest_dims))

    interpolated_data = weight_lower.unsqueeze(-1) * lower_data + weight_upper.unsqueeze(-1) * upper_data
    return interpolated_data


def linear_interpolation(data, x_old, x_new, normalize=True):
    """
    Perform linear interpolation to adjust the sequence length for a batch of sequences.

    Parameters:
    - data (torch.Tensor): Input data tensor of shape [batch_size, seq_len].
    - x_old (array-like): Original sequence indices.
    - x_new (array-like): Target sequence indices.
    - normalize (bool): Whether to normalize the interpolated data.

    Returns:
    - torch.Tensor: Adjusted data tensor of shape [batch_size, new_seq_len].
    """
    interpolated_seqs = []
    x_old = np.asarray(x_old)
    x_new = np.asarray(x_new)

    for i in range(data.shape[0]):
        seq_np = data[i].cpu().numpy()
        linear_interp = interp1d(x_old, seq_np, kind='linear', fill_value="extrapolate")
        new_seq_np = linear_interp(x_new)

        if normalize:
            new_seq_np /= np.max(np.abs(new_seq_np)) if np.max(np.abs(new_seq_np)) != 0 else 1

        interpolated_seqs.append(torch.from_numpy(new_seq_np).to(data.device))

    return torch.stack(interpolated_seqs, dim=0).float()


def cubic_spline(data, x_old, x_new, normalize=True):
    """
    Perform cubic spline interpolation to adjust the sequence length for a batch of sequences.

    Parameters:
    - data (torch.Tensor): Input data tensor of shape [batch_size, seq_len].
    - x_old (array-like): Original sequence indices.
    - x_new (array-like): Target sequence indices.
    - normalize (bool): Whether to normalize the interpolated data.

    Returns:
    - torch.Tensor: Adjusted data tensor of shape [batch_size, new_seq_len].
    """
    interpolated_seqs = []
    x_old = np.asarray(x_old)
    x_new = np.asarray(x_new)

    for i in range(data.shape[0]):
        seq_np = data[i].cpu().numpy()
        cs = CubicSpline(x_old, seq_np, bc_type='natural')
        new_seq_np = cs(x_new)

        if normalize:
            new_seq_np /= np.max(np.abs(new_seq_np)) if np.max(np.abs(new_seq_np)) != 0 else 1

        interpolated_seqs.append(torch.from_numpy(new_seq_np).to(data.device))

    return torch.stack(interpolated_seqs, dim=0).float()


def replace_out_of_bounds_y(data, x_new, x_old_range, fixed_value):
    """
    Replace values in the data corresponding to x-axis points outside the original range with a fixed value.

    Parameters:
    - data (torch.Tensor): Interpolated y-axis data.
    - x_new (array-like): Interpolated x-axis values.
    - x_old_range (tuple): Original x-axis range as (min, max).
    - fixed_value (float): Value to replace out-of-bounds data.

    Returns:
    - torch.Tensor: Data tensor with out-of-bounds values replaced.
    """
    if not isinstance(data, torch.Tensor):
        data = torch.tensor(data)
    if not isinstance(x_new, torch.Tensor):
        x_new = torch.tensor(x_new, dtype=torch.float32)

    x_old_min, x_old_max = x_old_range
    out_of_bounds_mask = (x_new < x_old_min) | (x_new > x_old_max)
    data[out_of_bounds_mask] = fixed_value

    return data


def interpolate(x_data, y_data, target_length=None, interpolator=nearest_neighbor):
    """
    Interpolate all sequences in x_data and y_data to a target length.

    Parameters:
    - x_data (dict): Input data dictionary.
    - y_data (dict): Output data dictionary.
    - target_length (int, optional): Target sequence length. Defaults to the maximum length among sequences.
    - interpolator (callable): Interpolation function to use.

    Returns:
    - tuple: Interpolated x_data and y_data dictionaries.
    """
    max_length = max([data.shape[1] for data in x_data.values()] +
                     [data.shape[1] for data in y_data.values()])

    if target_length is None:
        target_length = max_length
    elif target_length < max_length:
        raise ValueError("Target length cannot be smaller than the maximum sequence length.")

    for key in x_data:
        if x_data[key].shape[1] < target_length:
            x_data[key] = interpolator(x_data[key], target_length)

    for key in y_data:
        if y_data[key].shape[1] < target_length:
            y_data[key] = interpolator(y_data[key], target_length)

    return x_data, y_data


def merge_tensors(data_dict):
    """
    Merge tensors from a dictionary into a single tensor.

    Parameters:
    - data_dict (dict): Dictionary of tensors to merge. Each tensor must have the same first dimension.

    Returns:
    - torch.Tensor: Merged tensor concatenated along the second dimension.
    """
    tensors_list = [data.reshape(data.shape[0], -1, 1) for data in data_dict.values()]
    return torch.cat(tensors_list, dim=2)

def copy_files(src_dir, dst_dir):
    """
    Copy all files and subdirectories from the source directory to the destination directory.

    Parameters:
    - src_dir (str): Path to the source directory.
    - dst_dir (str): Path to the destination directory.
    """
    # Check if the source directory exists
    if not os.path.exists(src_dir):
        print("Source directory does not exist. Please check the path.")
        return

    # Create the destination directory if it does not exist
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # Iterate through files and subdirectories in the source directory
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)

        # Recursively copy subdirectories
        if os.path.isdir(src_path):
            copy_files(src_path, dst_path)
        else:
            # Copy individual files
            shutil.copy2(src_path, dst_path)


def set_seed(seed):
    """
    Set the random seed for reproducibility across various libraries.

    Parameters:
    - seed (int): The seed value to set.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def display_system_info():
    """
    Collect and display system and hardware specifications.

    Returns:
    - dict: A dictionary containing system and hardware information.
    """
    system_info = {
        'platform': platform.system(),
        'platform_release': platform.release(),
        'platform_version': platform.version(),
        'architecture': platform.machine(),
        'cpu': platform.processor(),
        'ram': f"{round(psutil.virtual_memory().total / (1024.0 ** 3))} GB"
    }

    if torch.cuda.is_available():
        system_info['gpu'] = torch.cuda.get_device_name(0)
        system_info['gpu_count'] = torch.cuda.device_count()
    else:
        system_info['gpu'] = None
        system_info['gpu_count'] = 0

    # Print system and hardware information
    print("### System and Hardware Specifications ###")
    print(f"Operating System: {system_info['platform']} {system_info['platform_release']} (Version: {system_info['platform_version']})")
    print(f"Architecture: {system_info['architecture']}")
    print(f"CPU: {system_info['cpu']}")
    print(f"Memory: {system_info['ram']}")
    if 'gpu' in system_info:
        print(f"GPU: {system_info['gpu']}")
        print(f"Number of GPUs: {system_info['gpu_count']}")
    else:
        print("GPU: No GPU available")
    print("########################################")

    return system_info


def loss_import(module_name, class_name):
    """
    Dynamically import a specific class from a module.

    Parameters:
    - module_name (str): The name of the module (e.g., "R2").
    - class_name (str): The name of the class to import (e.g., "R2_Advanced").

    Returns:
    - class: The imported class.

    Raises:
    - ImportError: If the module cannot be found.
    - AttributeError: If the class does not exist in the module.
    """
    module_path = f"losses.{module_name}"

    try:
        # Dynamically import the module
        module = importlib.import_module(module_path)

        # Retrieve the specific class from the module
        return getattr(module, class_name)
    except ImportError:
        raise ImportError(f"Module 'losses.{module_name}' not found.")
    except AttributeError:
        raise AttributeError(f"Class '{class_name}' not found in module 'losses.{module_name}'.")


def load_loss_function(module_path: str):
    """
    Dynamically import a loss function or class from a given module.

    Parameters:
    - module_path (str): The full module path including the function/class name (e.g., 'losses.MAE.MAE').

    Returns:
    - Callable: The imported function or class.

    Raises:
    - ImportError: If the module cannot be found.
    - AttributeError: If the function/class does not exist in the module.
    - TypeError: If the retrieved object is not callable.
    """
    try:
        # Extract module name and function/class name
        *module_parts, function_name = module_path.split('.')
        module_name = ".".join(module_parts)

        # Dynamically import the module
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        raise ImportError(f"Module '{module_name}' not found. Please check if the module exists.")

    try:
        # Retrieve the function/class with the given name
        func = getattr(module, function_name)
    except AttributeError:
        raise AttributeError(f"Module '{module_name}' does not contain an attribute '{function_name}'. "
                                f"Please check if it is correctly defined in '{module_name}.py'.")

    # Ensure the function is callable
    if not callable(func):
        raise TypeError(f"The attribute '{function_name}' in module '{module_name}' is not callable. "
                        "Please ensure it is a function or a class.")

    return func


def safe_path(path: str) -> str:
    """
    Convert a relative or absolute path to an absolute Windows-compatible path.
    If the path exceeds 260 characters on Windows, add the '\\\\?\\' prefix.

    Parameters:
    - path (str): Relative or absolute file/folder path.

    Returns:
    - str: Safe absolute path (with '\\\\?\\' prefix if needed on Windows).
    """
    abs_path = os.path.abspath(path)

    # Add '\\\\?\\' prefix if the path exceeds 260 characters on Windows
    abs_path = r"\\?\{}".format(abs_path)

    return abs_path