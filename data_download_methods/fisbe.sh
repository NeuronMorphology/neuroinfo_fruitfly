#!/bin/bash
#SBATCH -J fisbe-download
#SBATCH -n 2
#SBATCH --time=6:00:00
#SBATCH --mem=24g
#SBATCH --account=torch_pr_61_general
#SBATCH --output=fisbe.out
#SBATCH --error=fisbe.err


mkdir -p datasets/fisbe
echo "[$(date)] Starting download..."
curl -L -s -w "[$(date)] Download complete: %{size_download} bytes, %{time_total}s\n" \
  https://zenodo.org/api/records/10875063/files-archive -o datasets/fisbe/archive.zip
echo "[$(date)] Extracting..."
unzip -o datasets/fisbe/archive.zip -d datasets/fisbe/
rm datasets/fisbe/archive.zip
echo "[$(date)] Done."
