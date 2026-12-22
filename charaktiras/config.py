# Load the YAML configuration and look up nested settings by dotted key.

import yaml
from pathlib import Path
from typing import Dict, Any
from copy import deepcopy


class Config:
    def __init__(self, config_path: Path):
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config.yaml"
        
        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)
    
    def get(self, key: str, default=None) -> Any:
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def to_dict(self) -> Dict[str, Any]:
        return deepcopy(self._config)

# Global config instance
config = None


def load_config(config_path: Path) -> Config:
    global config
    config = Config(config_path)
    return config
