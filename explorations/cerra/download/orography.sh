#!/bin/bash
#$ -N cerra_orog
#$ -q long
#$ -pe smp 1
#$ -l h_rt=86400
#$ -j y
#$ -o <SETUP>/cerra/orography.log
export LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
<SETUP>/cerraenv/bin/python -u <SETUP>/cerra/download_orography.py
echo "end rc=$?"
