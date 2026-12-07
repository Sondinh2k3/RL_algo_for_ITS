source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH=$SUMO_HOME/tools
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
