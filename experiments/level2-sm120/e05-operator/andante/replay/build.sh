#!/usr/bin/env bash
# Preserve the E5 command while the replay engine lives in the model.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
exec bash "$here/../../../../../model/hybrid/workloads/csa/replay/build.sh" "$@"
