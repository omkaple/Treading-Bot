"""
Config Loader
=============
Utility to load settings.yaml and secrets.yaml into Python dicts.
Used by every other module so they don't have to deal with file paths.
"""

import os
import yaml

# ------------------------------------------------------------------
# Paths (relative to the project root)
# ------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
SECRETS_PATH = os.path.join(_PROJECT_ROOT, "config", "secrets.yaml")


def load_settings(path: str = SETTINGS_PATH) -> dict:
    """Load the main settings.yaml and return it as a Python dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_secrets(path: str = SECRETS_PATH) -> dict:
    """
    Load API secrets from secrets.yaml.

    Raises a helpful error if the file hasn't been created yet.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Secrets file not found at {path}.\n"
            "Please copy config/secrets.yaml.example -> config/secrets.yaml "
            "and fill in your Delta Exchange India credentials.\n"
            "Get your API key at: https://india.delta.exchange -> Settings -> API Keys"
        )
    with open(path, "r") as f:
        return yaml.safe_load(f)


# Quick test: if you run this file directly, it prints the loaded config.
if __name__ == "__main__":
    settings = load_settings()
    print("Settings loaded successfully:")
    for section, values in settings.items():
        print(f"\n[{section}]")
        if isinstance(values, dict):
            for k, v in values.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {values}")
