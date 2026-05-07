#!/bin/bash

cd /app/src
conda env create -f environment.yml || true

source /opt/conda/etc/profile.d/conda.sh
conda activate pre

echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc
echo "conda activate pre" >> ~/.bashrc
#exec "$@"

tail -f /dev/null
