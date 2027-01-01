#!/usr/bin/env bash
# Runs the agent version adopted from the repo, or the one baked into the image.
# A repo version that dies 3 times without staying up for 2 minutes is rejected.
set -eu
dir="$AUTODEPLOY_DATA/agent"
agent=/opt/autodeploy/agent.py
mkdir -p "$dir"

if [ -f "$dir/current.py" ]; then
  boots=$(( $(cat "$dir/boots" 2>/dev/null || echo 0) + 1 ))
  if [ "$boots" -gt 3 ]; then
    echo "adopted agent keeps crashing, going back to the built-in one"
    mv "$dir/current.py" "$dir/rejected.py"
    rm -f "$dir/boots"
  else
    echo "$boots" > "$dir/boots"
    agent="$dir/current.py"
  fi
fi

export AUTODEPLOY_SELF_UPDATE="${AUTODEPLOY_SELF_UPDATE:-1}"
export GIT_TERMINAL_PROMPT=0  # fail instead of asking for a login
exec python3 "$agent"
