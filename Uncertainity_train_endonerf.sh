#!/bin/bash
#SBATCH --account=project_2017044
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:v100:1

#SBATCH --output=/scratch/project_2017044/logs2/train_%j.out
#SBATCH --error=/scratch/project_2017044/logs2/train_%j.err

module purge
module load pytorch
source /projappl/project_2017044/atoofa/nerf_env/bin/activate

export TMPDIR=/scratch/project_2017044/tmp
mkdir -p $TMPDIR

export TORCH_HOME=/scratch/project_2017044/torch_cache
export XDG_CACHE_HOME=/scratch/project_2017044/.cache

mkdir -p /scratch/project_2017044/logs2
mkdir -p /scratch/project_2017044/torch_cache
mkdir -p /scratch/project_2017044/.cache

cd /projappl/project_2017044/EndoNerf

python3 -u run_endonerf.py \
    --config configs/example.txt \
    --N_iter 50000 \
    --i_weights 5000 \
    --i_img 999999 \
    --lambda_unc 0.02 \
    --no_depth_refine