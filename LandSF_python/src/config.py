import os
import argparse
import yaml



def parse_args():
    parser = argparse.ArgumentParser(description='Train Diffusion Model')
    parser.add_argument('--path_config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()

    with open(args.path_config, 'r') as f:
        opt = yaml.safe_load(f)

    return opt
