#!/usr/bin/env bash
# Copy fr3_ball_place to the robot PC (~/fr3_ws/src, next to the twin's packages), build it and
# link the fr3ballplace script into ~/.local/bin. Starts nothing. Uses the twin's site.env
# (ROBOT_PC, ROBOT_PC_KEY); deploy the twin first (franka-digital-twin: ./run.sh deploy-robot),
# since this package imports fr3_twin_commander and fr3ballplace calls fr3twin.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TWIN_DIR="${TWIN_DIR:-$HERE/../../franka-digital-twin}"
[[ -f "$TWIN_DIR/site.env" ]] && source "$TWIN_DIR/site.env"
HOST="${ROBOT_PC:?set ROBOT_PC=user@host in franka-digital-twin/site.env}"
KEY="${ROBOT_PC_KEY:-$HOME/.ssh/id_ed25519}"
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -i "$KEY" ${ROBOT_PC_SSH_OPTS:-})
rsync -a --delete --exclude __pycache__ -e "${SSH[*]}" "$HERE/fr3_ball_place/" "$HOST:fr3_ws/src/fr3_ball_place/"
"${SSH[@]}" "$HOST" bash -s <<'REMOTE'
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source ~/fr3_ws/install/setup.bash
cd ~/fr3_ws
colcon build --symlink-install --packages-select fr3_ball_place 2>&1 | tail -3
mkdir -p ~/.local/bin
ln -sfn ~/fr3_ws/src/fr3_ball_place/scripts/fr3ballplace ~/.local/bin/fr3ballplace
REMOTE
echo "Deployed fr3_ball_place (fr3ballplace linked into ~/.local/bin)"
