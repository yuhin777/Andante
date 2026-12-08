#!/usr/bin/env bash
# Compatibility entry point for existing experiment scripts.
exec bash "$(dirname "$0")/../tools/flashgpu-sim/build.sh" "$@"
