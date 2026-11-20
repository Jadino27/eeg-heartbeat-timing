"""
Experiment logger — saves configuration, git info, and run metadata.

Creates a JSON config file at the start of each run for reproducibility.
"""

import json
import os
import subprocess
import sys
from datetime import datetime


def get_git_info():
    """Get current git hash and branch."""
    info = {}
    try:
        info["git_hash"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        info["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        # Check for uncommitted changes
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode().strip()
        info["git_dirty"] = len(status) > 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        info["git_hash"] = "unknown"
        info["git_branch"] = "unknown"
        info["git_dirty"] = None
    return info


def log_experiment(args, logdir, extra=None):
    """Save experiment configuration to logdir/config.json.

    Args:
        args: argparse Namespace with all hyperparameters
        logdir: directory where TensorBoard logs are saved
        extra: optional dict with additional info (e.g., param counts)

    Returns:
        path to saved config.json
    """
    os.makedirs(logdir, exist_ok=True)

    config = {
        "timestamp": datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "args": {k: v for k, v in vars(args).items()
                 if not k.startswith("_") and k != "device"},
    }
    config.update(get_git_info())

    if extra:
        config["extra"] = extra

    path = os.path.join(logdir, "config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2, default=str)

    return path
