#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
#SBATCH --job-name=fire-ppo-B5-test
#SBATCH --output=logs-B5-test-%j.out
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl matplotlib/3.10.3-gfbf-2025a
cd /data/leuven/394/vsc39479/deep_learning/Project_1/VSC_Wildfire/deep_learning_B_5/wildfire_kit_v4
source venv/bin/activate
python train_ppo.py --steps 4096 --n-envs 2 --n-steps 512 --seed 42 --device cpu --size 128 --maps rolling_hills,mountain_valley,dense_forest,farmland --test-maps lake_shore,urban_interface --difficulty easy,medium --test-difficulty medium --fire-models rothermel --test-fire-models rothermel --eval-episodes 1 --ent-coef 0.005 --re-weight 20 --rc-weight 5 --out runs/B5_test
