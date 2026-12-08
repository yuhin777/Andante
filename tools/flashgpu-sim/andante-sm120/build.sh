#!/usr/bin/env bash
# The extension shares the complete CSA patch stack and publication profile.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec bash "$here/../rtx5090/build-release.sh" --hybrid "$@"
