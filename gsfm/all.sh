#!/usr/bin/env bash
set -euo pipefail



# python3 scripts/run_centralized.py > 0.run_centralized.out
# python3 scripts/run_fl_aim3a.py > 1.run_fl_aim3a.out
python3 scripts/run_fl_aim3b.py > 2.run_fl_aim3b.out
# python scripts/run_fl_stadard_dp.py > 3.run_fl_stadard_dp.out