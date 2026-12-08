#!/bin/bash
# Download the four private organizer datasets from Kaggle to /scratch (about 57 GB; one-time, a few hours at most).
#SBATCH --job-name=wf-download
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
test -f "$HOME/.kaggle/kaggle.json" || { echo "Missing ~/.kaggle/kaggle.json (see README)"; exit 1; }
chmod 600 "$HOME/.kaggle/kaggle.json"
RAW="/scratch/$USER/wildfire/raw"
mkdir -p "$RAW"
USER_K=$(python -c "import json; print(json.load(open('config.json'))['kaggle_user'])")
for ds in $(python -c "import json; print(' '.join(json.load(open('config.json'))['kaggle_datasets']))"); do
    if [ -f "$RAW/$ds/.done" ]; then echo "$ds: already downloaded"; continue; fi
    echo "== $ds  ($(date))"
    mkdir -p "$RAW/$ds"
    kaggle datasets download -d "$USER_K/$ds" -p "$RAW/$ds" --unzip
    # Kaggle may keep the per-folder zips of notebook 01 ("--dir-mode zip") as zips inside the download: unpack them
    for z in "$RAW/$ds"/*.zip; do
        [ -e "$z" ] || continue
        echo "   unpacking $(basename "$z")"
        python -c "import sys, zipfile; z = sys.argv[1]; zipfile.ZipFile(z).extractall(z[:-4])" "$z"   # train.zip -> train/
        rm -f "$z"
    done
    touch "$RAW/$ds/.done"
    du -sh "$RAW/$ds"
done
echo "== All done ($(date)). Next: sbatch 02_prepare.sbatch"
