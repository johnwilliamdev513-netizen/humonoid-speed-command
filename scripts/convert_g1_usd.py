"""Pre-convert the G1 URDF to a cached USD file (run once before play/train on Windows).

The URDF importer can crash on Windows when converting into random /tmp folders under
concurrent mesh export. This script writes a stable cache under the assets tree so later
runs skip conversion.

Usage::

    python scripts/convert_g1_usd.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Pre-convert G1 URDF to cached USD.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

from isaaclab.sim.converters import UrdfConverter

from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG, G1_USD_DIR

converter = UrdfConverter(G1_CYLINDER_CFG.spawn)
print(f"[INFO] G1 USD cache directory: {G1_USD_DIR}")
print(f"[INFO] G1 USD file: {converter.usd_path}")

simulation_app.close()
