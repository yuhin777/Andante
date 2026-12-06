#!/usr/bin/env bash
# Install in an existing, private copy of the publication source before make.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
sim=$(cd "$1" && pwd)
git -C "$sim" apply --check "$here/endpoint.patch"
git -C "$sim" apply "$here/endpoint.patch"
cp "$here"/{b_endpoint.cc,b_endpoint.hpp,b_rank.hpp,mailbox.h} "$sim/src/gpgpu-sim/"
