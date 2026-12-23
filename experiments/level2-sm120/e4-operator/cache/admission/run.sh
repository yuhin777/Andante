#!/bin/bash
set -euo pipefail
mkdir output
python3 -B variant.py
cp *.py *.cu *.json *.sh *.md output/
sha256sum inputs.tar.gz *.py *.cu *.json *.sh *.md >output/code.sha256
tar xzf inputs.tar.gz
images=/data/andante-cache-1222
ln -s "$images/addresses" addresses
export PYTHONPATH="$images" LD_LIBRARY_PATH="$images:${LD_LIBRARY_PATH:-}"
nvidia-smi -q >output/before.txt
nvcc --version >output/cuda.txt
nvcc -O3 -std=c++17 -Xcompiler -fPIC --shared -arch=sm_120 -lineinfo -Xptxas=-v placed.cu -o proxy.so
cuobjdump -res-usage proxy.so >output/resources.txt
python -m pip freeze >output/installed.txt
python -B -u placement.py 5090 test time "$images"
nvidia-smi -q >output/after.txt
