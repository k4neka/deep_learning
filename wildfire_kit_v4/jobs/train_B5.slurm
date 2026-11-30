#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --job-name=fire-ppo-B5
#SBATCH --output=logs-B5-%j.out
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl matplotlib/3.10.3-gfbf-2025a
cd /data/leuven/394/vsc39479/deep_learning/Project_1/VSC_Wildfire/deep_learning_B_5/wildfire_kit_v4
source venv/bin/activate
python train_ppo.py --steps 500000 --n-envs 16 --subproc --seed 42 --device cpu --size 128 --maps rolling_hills,mountain_valley,dense_forest,farmland --test-maps lake_shore,urban_interface --difficulty easy,medium --test-difficulty medium --fire-models rothermel --test-fire-models rothermel --eval-episodes 20 --ent-coef 0.005 --re-weight 20 --rc-weight 5 --out runs/B5_rc5
python render.py --policy ppo --model runs/B5_rc5/model.zip --drones 3 --map lake_shore --fire-model rothermel --out runs/B5_rc5/ppo3_unseen_map.mp4
