#!/bin/bash
# Double-click this file (or run ./run_robot.command) to start the robot sim.
# It uses the local Python environment at ~/robotarm_env (kept OUTSIDE iCloud
# so it loads fast and reliably).
cd "$(dirname "$0")"
exec "$HOME/robotarm_env/bin/python" run.py
