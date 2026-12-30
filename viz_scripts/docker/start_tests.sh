#!/bin/bash
set -e  # Exit on error

# change python environment
pwd
source setup/activate.sh || exit 1
conda env list
cd saved-notebooks/tests || exit 1

echo "Starting unit tests..."
TEST_STUDY=program PYTHONPATH=/usr/src/app coverage run -m pytest . -v

# Both studies are restored by db-restore; the plot tests also run against the timeuse database
echo "Starting timeuse plot tests..."
TEST_STUDY=timeuse PYTHONPATH=/usr/src/app coverage run -a -m pytest test_generate_plots.py -v

coverage report
