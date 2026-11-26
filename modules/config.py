"""
Minimal config for standalone Upscale WebUI.
Only paths needed for upscaling.
"""
import os
import json

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(root, 'config.txt')

config_dict = {}

# Load user config
try:
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
except Exception as e:
    print(f'Failed to load config: {e}')


def get_path(key, default):
    v = os.getenv(key) or config_dict.get(key)
    if v and os.path.isdir(v):
        return v
    v = os.path.abspath(os.path.join(root, default))
    os.makedirs(v, exist_ok=True)
    return v


path_upscale_models = get_path('path_upscale_models', 'models/upscale_models')
path_outputs = get_path('path_outputs', 'outputs')
