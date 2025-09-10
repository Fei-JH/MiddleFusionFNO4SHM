# -*- coding: utf-8 -*-
"""
Created on Thu Feb 14 17:51:30 2025 (JST)

@author: Jinghao FEI
"""


# Standard library imports
import copy
import os
import platform
import psutil
from datetime import datetime

# Third-party library imports
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
# Attempting to import wandb (optional dependency)
try:
    import wandb
    wandb_loaded = True
except ImportError:
    wandb_loaded = False

# Custom module imports
from models.FNO1d import FNO1d
from experiments.train_model import train_1d
from experiments.scheduler import ExpLRScheduler, SinExpLRScheduler
from utilities import utilkit as kit

#%%
def run_train_1d(config, config_name, device, model_class, use_wandb=False, sweep=False):
    
    randomseed = config["randomseed"]
    kit.set_seed(randomseed)
    
    # Print system information
    system_info = {
        'platform': platform.system(),
        'platform_release': platform.release(),
        'platform_version': platform.version(),
        'architecture': platform.machine(),
        'cpu': platform.processor(),
        'ram': f"{round(psutil.virtual_memory().total / (1024.0 **3))} GB"
    }
    if torch.cuda.is_available():
        system_info['gpu'] = torch.cuda.get_device_name(0)
        system_info['gpu_count'] = torch.cuda.device_count()
    print("### System and Hardware Specifications ###")
    for k, v in system_info.items():
        print(f"{k}: {v}")
    print("########################################")
    
    # Initialize Wandb (if used)
    try:
        import wandb
        wandb_loaded = True
    except ImportError:
        wandb_loaded = False
    if wandb_loaded and use_wandb:
        from datetime import datetime
        now = datetime.now()
        date_time = now.strftime("%y%m%d%H%M")
        wandb.require("core")
        if sweep:
            run = wandb.init(name=f"{config['project']['case']}",
                             config=config,
                             reinit=True)
        else:
            run = wandb.init(project=f"{config['project']['recorded_name']}",
                             name=f"{config['project']['case']}",
                             config=config,
                             reinit=True
                             )
        wandb.config.update(system_info)
    else:
        run = None
        
    data_name = config["data"]["data"]
    traindata = config["data"]["subset"]
    validdata = config["data"]["validset"]
    
    # Load training data
    train_dict = torch.load(f"./datasets/{data_name}/{traindata}.pt", map_location="cpu")
    train_dict = {k: v.to(device) for k, v in train_dict.items()}
    train_dataset = TensorDataset(train_dict['mode'], train_dict['freq'], train_dict['dmg'])
    train_loader = DataLoader(train_dataset, batch_size=config["train"]["batch_size"], shuffle=True)
    
    # Load validation data
    valid_dict = torch.load(f"./datasets/{data_name}/{validdata}.pt", map_location="cpu")
    valid_dict = {k: v.to(device) for k, v in valid_dict.items()}
    valid_dataset = TensorDataset(valid_dict['mode'], valid_dict['freq'], valid_dict['dmg'])
    valid_loader = DataLoader(valid_dataset, batch_size=config["train"]["batch_size"], shuffle=False)
    
    # Initialize model: parameters are
    # (in_channels, mode_in_dim, freq_in_dim, embed_dim, fno_modes, fno_layers, out_channels)
    model = model_class(config["train"]["in_channels"]+1,
                        config["model"]["itplen"],
                        config["model"]["freq_in_len"],
                        config["model"]["embed_dim"],
                        config["model"]["modes"],
                        config["model"]["F_layers"],
                        config["train"]["out_channels"]).to(device)
    
    total_params = sum(p.numel() for p in model.parameters()) 
    if wandb and use_wandb:
        wandb.config.update({"total_params": total_params})
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["learning_rate"], weight_decay=config["train"]["weight_decay"])
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["train"]["step_size"], gamma=config["train"]["gamma"])
    scheduler = ExpLRScheduler(optimizer, warmup_epochs=20, decay_rate=0.96, initial_ratio=0)
    # scheduler = SinExpLRScheduler(optimizer, warmup_epochs=20, decay_rate=0.96, initial_ratio=0, sin_amplitude=0.1, sin_frequency=0.1)
    
    results_path = config["paths"]["results_path"]
    config_intask = copy.deepcopy(config)
    if "status" in config_intask:
        del config_intask["status"]
    config_intask["system_info"] = system_info
    config_intask["model"]["total_params"] = total_params
    file_path = os.path.join(results_path, config_name)
    file_path = kit.safe_path(file_path)
    with open(file_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_intask, f, default_flow_style=False, allow_unicode=True)
    del file_path
    
    model = train_1d(config,
                     config_name,
                     model,
                     device,
                     train_loader,
                     valid_loader,
                     optimizer,
                     scheduler,
                     results_path,
                     wandb=run,
                     ckpt=False,
                     wandb_loaded=wandb_loaded,
                     use_wandb=use_wandb,
                     use_tqdm=False,
                     calc_stats=True)
    
    return model


#%%
# Import all models (assuming each model file is in the models folder)
from models.FusionFNO import MFFNO_concat 
from models.FusionFNO import EFFNO_simple


directory = "./configs" 
yaml_files = [f for f in os.listdir(directory) if f.endswith(('.yaml', '.yml'))]

# yaml_files = ['EXP4-CA_FNO_qmode-Beam01_T5000-DR-250303-142320.yaml']

for config_name in yaml_files:
    # config_name = "EXP1-CA_FNO_qmode-Beam01_T500-DR-250214-152337.yaml"
    with open(f"./configs/{config_name}", "r") as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)
        
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    
    # Define a dictionary of models (abbreviated names)
    model_classes = {
        # Early Fusion FNO Variants
        "MFFNO_concat": MFFNO_concat,
        "EFFNO_simple": EFFNO_simple,
    }
    # sweep is for wandb hyperparameter tuning, set it to False for normal training
    trained_model = run_train_1d(config, config_name, device, model_classes[config["model"]["model"]], use_wandb=False, sweep=False)
