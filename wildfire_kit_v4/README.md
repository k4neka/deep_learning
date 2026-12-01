## B8 — Macro Actions and Forgotten-Fire Penalty

### 1. Objective

B8 investigates whether replacing primitive drone actions with higher-level macro actions improves wildfire monitoring behaviour.

Instead of selecting an individual movement or altitude action at every step, the policy selects a target sector and an altitude. A low-level controller then moves the drone towards the selected sector.

The experiment also examines whether combining macro actions with the forgotten-fire penalty introduced in B7 improves the policy's ability to revisit and monitor the fire front.

### 2. Macro Action Design

The action space consists of:

- **Target sector:** the map is divided into an 8 × 8 grid.
- **Target altitude:** one of three altitude levels (0, 1 or 2).

This results in 192 possible macro actions (8 × 8 × 3).

Each macro action is executed for up to 8 low-level simulation steps. The low-level controller handles the movement towards the selected sector and the corresponding altitude adjustment.

The macro environment retains the existing observation structure and wildfire simulation.

### 3. Experimental Setup

B8 consists of two experiments:

| Setting | B8a | B8b |
|---|---|---|
| Action mode | Macro | Macro |
| Macro grid | 8 × 8 | 8 × 8 |
| Macro horizon | 8 | 8 |
| Exploration reward (R_E) | 20 | 20 |
| Coverage reward (R_C) | 1 | 1 |
| Forgotten-fire penalty (R_F) | 0 | 5 |
| Entropy coefficient | 0.005 | 0.005 |
| Requested training steps | 500,000 | 500,000 |
| Random seed | 42 | 42 |
| Parallel environments | 16 | 16 |
| Fire model | Rothermel | Rothermel |

B8a investigates the effect of macro actions without the forgotten-fire penalty.

B8b combines macro actions with the B7 forgotten-fire penalty (`--forget-weight 5`). As in B7, enabling this penalty also disables episode termination on drone loss during training, unless explicitly overridden. Therefore, the comparison between B8a and B8b includes both the additional reward term and this training behaviour change.

Both experiments use the same training maps, held-out maps, difficulty settings and evaluation configuration.

### 4. Evaluation

Both policies are evaluated using deterministic and stochastic action selection.

The evaluation includes the training maps and previously unseen maps, with 20 episodes per map split. The comparison includes the existing baseline policies (random, lawnmower and greedy) and the PPO policies.

The evaluation focuses on:

- Episode return and criticality-weighted information staleness.
- Fire detection and fire coverage.
- Criticality-weighted fire coverage.
- Drone losses caused by heat or battery depletion.
- Altitude distribution and monitoring behaviour.

### 5. Results and Conclusion

Results: pending.

The purpose of B8 is to determine whether higher-level macro actions provide a more effective control strategy for wildfire monitoring, and whether combining them with the forgotten-fire penalty improves monitoring behaviour.

### B7: Forgotten-fire penalty (R_F)

**Idea.** Inspired by the `forget` term in the classmate's PoC environment. The
agent is penalised for burning cells that have not been seen recently from a
low altitude. The aim is to make the policy revisit and patrol the fire front
instead of hovering at altitude 2, where the whole fire is always visible.

**Reward definition.** B7 uses the B4 reward (R_E weight 20) plus one extra
term, per step:

    stale_c = clip(1 - (fresh_c - 0.3) / 0.3, 0, 1)      for each burning cell c
    R_F     = mean over burning cells of stale_c
    r_t     = r_t(B4) - F * R_F                            with F = 5 (--forget-weight 5)

- `fresh_c`  is the freshness of cell c. A look sets it to the quality of the
  view (altitude 0/1/2 -> 1.0/0.6/0.3, `QUALITY` in env.py) and it then decays
  by 1/60 per step (`age_cap` = 60) until the cell is looked at again.: it decays with the time since the cell
  was last observed and is scaled by the view quality, which depends on
  altitude. Altitude 2 has quality 0.3.
-  A view from altitude 0 or 1 gives `stale = 0` for the observed cells. It
  rises back to 1 after ~18 steps (fresh falls from 0.6 to 0.3) unless the
  cells are looked at again. A view from altitude 2 never lowers the penalty
  (`stale = 1`), since fresh never exceeds 0.3 there.
- R_F is averaged over all burning cells (not only the front, not the maximum).

**Training change.** Passing `--forget-weight > 0` automatically sets
`end_on_loss = 0` in training (train_ppo.py, line 208) unless
`--train-end-on-loss` is given. In B7 training episodes therefore continue
after the drone is lost, while evaluation still ends the episode on loss (as
for B1-B6). B7 is thus *not* a clean single-change ablation against B4: it
combines the R_F term and the disabled end-on-loss.

**Evaluation.** Unchanged: old reward weights (E=2, D=3, C=1, FP=0.5, FN=0.5,
loss=5) so the return stays comparable with B1-B6, and `eval_goal_v3.py`
(6 maps x 20 episodes, medium, seeds 5000-5019). Single seed (42), so
differences are only reported when they exceed 2*sqrt(SE1^2 + SE2^2).

| policy | return | detected | alt0/1/2 | goodf_seen | near_share | move_near | rev_gap | losses |
|---|---|---|---|---|---|---|---|---|
| B4_det | 5.26 +- 0.50 | 97 | 0.04/0.48/0.48 | 0.03 | 0.25 | 1.88 | 27.0 +- 2.3 | 2 |
| B7_det | TODO | | | | | | | |
| B7_stoch | TODO | | | | | | | |

**Conclusion.** TODO (improved over B4: yes / no / no difference within noise).

**Caveats.** The weight F = 5 was not tuned. By a code-based estimate (not a
measurement) R_F is about 1 per step until the first low-altitude view, which
would make it much larger than the other reward terms. This is why the next
step is to measure R_F per step for B4, B7 and greedy before choosing the
weight for B8.
## B6 — Patrol Reward (R_P)

### 1. Changes Compared to Previous Experiments

The goal of the project is a drone that does not only find the fire and hover over it, but patrols along the fire front (moves up and down along it), so that firefighters always have fresh information. A closer look at B5 showed that its better fire coverage came mostly from flying at the highest altitude (altitude 2: widest view, lowest quality) for about 98 % of the time after the first detection, which keeps most of the fire in view without patrolling it. B6 tests whether a new reward term that pays only for fresh, good-quality looks changes this.

B6 is built on B4 (not on B5) and differs from it in a single training change: a new reward component R_P with weight 5 (`--rp-weight 5`). Everything else is identical to B4: 500k requested steps (540,672 actual), ent_coef 0.005, re_weight 20, rc_weight 1, loss weight 5, seed 42, 16 environments, Rothermel fire model. Evaluation still uses the old reward weights, so returns are comparable with B1–B5.

### 2. Code Changes

- **R_P (`env.py`, `train_ppo.py`):** R_P = sum(crit · max(0, fresh − 0.3)) / (sum(crit) + 1), i.e. it rewards only information fresher than 0.3, which looks from altitude 2 (quality 0.3) cannot give. The default weight is 0, so B4 and B5 remain reproducible. A first formula (age × view quality) was measured and rejected because it was almost proportional to R_C (R_C/R_P ≈ 27–38) and B5 reached 85 % of the greedy baseline's value. With the final formula the measured R_P per step is 0.0267 for greedy, 0.0071 for B4, 0.0017 for random, 0.0009 for B5 and 0 for lawnmower.
- **Merged code:** `train_ppo.py` now contains the options developed in parallel (reward presets, `--loss-weight`, macro actions) together with `--rc-weight` and `--rp-weight`. A short test run of the merged code reproduced the first training table of B5 (same seed).
- **Evaluation (all local, no credits):** `diag_ppo.py`, `diag_baselines.py` and `eval_goal.py` / `eval_goal_v2.py` / `eval_goal_v3.py`. Metrics are computed on 6 maps × 20 episodes (medium, seeds 5000–5019) for the steps after the first detection: fire_age and front_age (age of the information on burning / front cells), fire_seen and front_seen, front_view, good_seen and goodf_seen (looks from altitude 0 and 1 only), share of time per altitude, rev_gap (steps between two looks at the same front cell), near_share (share of steps within 3 cells of the front) and move_near (distance moved per step near the front).

### 3. Results

All results come from a single training seed (42). Policy columns are the deterministic policy, 120 evaluation episodes, steps after the first detection (return and drone losses: whole episode).

| | B4 | B5 | B6 | greedy |
|---|---|---|---|---|
| return | 5.26 ± 0.50 | 1.47 ± 0.34 | 2.61 ± 0.42 | 11.49 ± 0.76 |
| fires detected (of 120) | 97 | 93 | 101 | 117 |
| good front view (goodf_seen) | 0.03 | 0.00 | 0.02 | 0.10 |
| altitude 0 / 1 / 2 | 0.04 / 0.48 / 0.48 | 0.00 / 0.02 / 0.98 | 0.12 / 0.12 / 0.76 | 0.00 / 0.98 / 0.02 |
| near front (near_share) | 0.25 | 0.58 | 0.53 | 0.83 |
| movement near front (cells/step) | 1.88 | 0.83 | 1.15 | 0.80 |
| drone losses, deterministic / stochastic (of 120) | 2 / 15 | 0 / 21 | 5 / 51 | 0 / 0 |

Paired comparison B6 − B4 (same episodes, difference ± 2 SE): return −2.66 ± 1.28 (significant); goodf_seen 0.00 ± 0.01 (no difference); share of time at altitude 2 +0.26 ± 0.09 (significant); movement near the front −0.75 ± 0.10 (significant). The number of detected fires is within noise. The stochastic policy lost the drone in 43 % of the episodes (B4: 12.5 %, difference above the threshold). In the final evaluation on unseen maps the deterministic policy spends 18 % of the time at altitude 0.

### 4. Conclusion and Future Work

B6 did **not** improve over B4: the return is lower, the share of fresh good-quality looks at the front did not increase, the drone still spends most of the time at altitude 2, and the stochastic policy loses the drone to heat much more often. Fire detection is unchanged within noise. Patrolling along the front was not achieved. Possible explanations (not verified): altitude 2 is a local optimum because it keeps almost all of the fire in view, and R_P rewards the state of freshness rather than going away and coming back, so it can be collected by staying near the fire or by descending to the dangerous altitude 0. The mechanism of the increased losses was not measured.

**Next steps:**
- Compare with the proof-of-concept environment developed in parallel (branch `exp/macro`) and transfer ideas that fit this simulator: macro actions (sector × altitude), a reward for refreshing stale cells when the drone returns to them, and a penalty for forgetting parts of the fire.
- Change one thing at a time and confirm only promising variants with additional seeds (43, 44).
- Evaluate with metrics that are not equal to the training reward (altitude shares, fresh looks from altitude 0/1, revisit gaps) together with return, detection and drone losses.

## B5 - increased RC reward

B5 vs. B4. B5 differs from B4 in a single change: the training weight of the R_C reward term (freshness of information on the critical parts of the fire) is 5 instead of 1 (--rc-weight 5). Everything else is identical: 500k steps, ent_coef 0.005, re_weight 20, seed 42. Evaluation still uses the old reward weights, so returns are comparable with B1–B4. Fire coverage improved: fire_cov for the deterministic policy is 0.059 on training maps (B4: 0.020) and 0.046 on unseen maps (B4: 0.014), with similar gains for the stochastic policy. All of these differences exceed the statistical threshold and reach the level of the greedy baseline. On the other metrics there is no improvement: the share of detected fires (93/120 and 107/120 vs. 97/120 and 100/120) and the censored detection latency are within noise, while the return and the post-detection return are significantly lower for the deterministic policy (ret_post 1.19 vs. 4.98). A possible explanation is that the policy now spends more effort staying on the fire than covering the map, but the reward components were not measured separately. Results come from a single seed (42), so marginal differences are only indicative.

## B4 — Increased Exploration Reward

### 1. Changes Compared to B3

B4 investigates whether providing a stronger exploration reward can improve the drone's ability to search for and detect fires.

The main change was increasing the exploration reward weight (\(R_E\)) from 2.0 to 20.0 during PPO training. All other main training parameters and the reward function remained unchanged from B3.

The experiment was designed to encourage more effective exploration and address the weak search behaviour observed in previous experiments.

### 2. Results and Observations

B4 showed a clear improvement over B3, particularly in the deterministic PPO policy.

The deterministic policy achieved a higher episode return, detected more fires and reduced detection latency. The stochastic policy also improved in several metrics, although its improvement was less pronounced.

Excessive hovering remained eliminated, while drone losses did not increase substantially. The policy also showed lower entropy, indicating more focused action selection.

Despite these improvements, PPO still did not consistently outperform the lawnmower and greedy baselines. In particular, fire detection remained challenging on the unseen urban interface map. The greedy baseline also maintained a higher overall return.

### 3. Conclusion and Future Work

Increasing the exploration reward produced a meaningful improvement in PPO performance, especially for the deterministic policy. The results support the hypothesis that a stronger exploration signal can improve fire detection, although the experiment used only one training seed, so the improvement still requires further confirmation.

An important remaining question is whether the improved performance comes from better map coverage or genuinely more effective fire searching and monitoring.

**Next steps:**
- Repeat B4 with additional random seeds to verify whether the improvement is consistent.
- Investigate the contribution of the exploration reward separately from fire detection and monitoring performance.
- Explore reward designs that encourage searching for fire rather than simply covering important map regions.
- Investigate the weaker performance on unseen maps, particularly urban interface environments.
- Further improve fire tracking after the initial detection, where PPO still performs below the greedy baseline.

**### 4. Additional Evaluation Metrics**

The evaluation function (`evaluate()` in `baselines.py`) was extended with two additional metrics: `fire_cov` and `fire_cov_crit`.

These metrics enable a more objective comparison between different policies, including policies trained with different reward functions. They are independent of the PPO training reward and do not affect policy behaviour or training.

- **Average Fire Coverage (`fire_cov`):** Measures the proportion of all currently burning cells that are detected by at least one drone at each time step.

- **Criticality-Weighted Fire Coverage (`fire_cov_crit`):** Measures the proportion of the total fire criticality that is detected by the drones. It uses the existing `criticality()` function, assigning greater importance to fires near houses and in forests.

Both metrics are calculated at each time step and averaged over the episode. Time steps without active fires are excluded. Episode-level means, standard deviations, the number of episodes containing fire, and the share of time steps with active fire are also recorded.

The metrics use the actual sensor detection mask, accounting for sensor visibility, altitude, detection probability, smoke and other existing detection limitations. Each burning cell is counted only once, even if detected by multiple drones.

No changes were made to the reward function, training procedure, policy behaviour or existing evaluation metrics. The new metrics are intended exclusively for comparing fire detection and monitoring performance across different policies.


## B3 — PPO Entropy and Training Duration Experiment

B3 investigates whether reducing PPO's exploration entropy and training duration improves the learned drone monitoring policy.

### 1. Changes Compared to B2

B3 retains the B2 reward function, reward normalization and observation design. Two PPO training parameters were changed:

- **Entropy coefficient:** reduced from `0.02` to `0.005` to encourage the policy to move away from nearly uniform action selection.
- **Training duration:** reduced from 1,000,000 to 500,000 requested timesteps.

All other main training settings were kept unchanged, including the random seed (`42`), 16 parallel environments, Rothermel fire model, rollout length (`512`), batch size (`1024`), learning rate (`3e-4`) and discount factor (`0.98`).

The actual number of training timesteps was 540,672 due to PPO rollout batch alignment.

### 2. Evaluation and Diagnostics

B3 was evaluated using both deterministic and stochastic PPO policies.

The diagnostic evaluation covered six map types (four training maps and two unseen maps), with 20 episodes per map and difficulty set to medium. The same evaluation seeds (5000–5019) and simulation settings were used for B2 and B3 to enable a direct comparison.

The evaluation included:
- Episode return and its decomposition into pre-detection and post-detection reward.
- Fire detection rate and detection latency.
- Censored detection latency, assigning 300 steps to episodes in which the fire was not detected.
- Drone losses and hover-action frequency.
- Policy entropy and correlation between return and detection latency.

### 3. Results and Observations

The comparison between B2 and B3 did not reveal a statistically significant improvement in the main performance metrics.

The most notable behavioral change was the disappearance of excessive hovering in the deterministic policy: its hover frequency decreased from approximately 76–84% in B2 to 0% in B3. However, this did not translate into a meaningful improvement in fire detection or episode return.

The stochastic B3 policy performed significantly better than the random baseline in episode return, detection rate and censored detection latency. Nevertheless, it did not significantly outperform the stochastic B2 policy.

Both PPO policies remained substantially behind the lawnmower and greedy baselines. The lawnmower detected fires in all 120 diagnostic episodes, while the PPO policies achieved lower detection rates.

### 4. Conclusion

Reducing the entropy coefficient and training duration changed the deterministic policy's behavior but did not produce a statistically significant improvement over B2.

The results suggest that excessive policy entropy alone is unlikely to explain the poor PPO performance. A weak learning signal for exploration before the first fire detection remains a plausible limitation.

**Next step:** B4 will investigate whether strengthening the reward signal for exploration before the first fire detection can improve detection rate and reduce censored detection latency.



## B2 — Reward Redesign and PPO Training Improvements

### 1. Reward Function

The reward function was redesigned to better align PPO training with the wildfire monitoring objectives.

The reward consists of the following components:

- **Information gain (\(R_E\), weight 2.0):** rewards the acquisition of new information, with greater emphasis on critical areas and previously unobserved regions.
- **Fire detection (\(R_D\), weight 3.0):** rewards the correct detection of previously undetected active fire cells, weighted by their criticality.
- **Coverage (\(R_C\), weight 1.0):** rewards the current criticality-weighted monitoring coverage.
- **False positives (\(P_{FP}\), weight 0.5):** penalises incorrect fire detections.
- **False negatives (\(P_{FN}\), weight 0.5):** penalises missed active fire cells.
- **Drone loss (weight 5.0):** penalises drone loss caused by overheating.

The stagnation metric is still calculated for diagnostics, but its reward weight is set to zero.

### 2. Vector Normalization and PPO Training

B2 introduces several improvements to PPO training and evaluation:

- **Reward normalization:** Stable-Baselines3 `VecNormalize` normalizes rewards while leaving observations unchanged (`norm_obs=False`, `norm_reward=True`). Normalization is enabled by default and can be disabled using `--no-vecnorm`. The normalization statistics are saved to `vecnormalize.pkl`.
- **Deterministic and stochastic evaluation:** PPO is evaluated using both the most probable action (`ppo`) and sampled actions (`ppo_stoch`).
- **Configurable rollout length:** the new `--n-steps` argument controls the rollout length per environment (default: 512).
- **CPU resource warning:** a warning is displayed when the number of parallel environments exceeds the CPU cores available to the job.
- **Periodic model checkpoints:** the model is saved after every training chunk to preserve progress if the job reaches its time limit.

------


Changed reward function in env.py
### Modified Reward Function

The reward function was redesigned to encourage drones to efficiently monitor the wildfire area and maintain up-to-date information.

It consists of three main positive reward components:
- **Exploration reward (\(R_E\)):** Rewards the discovery and revisiting of previously unexplored or outdated cells.
- **Detection reward (\(R_D\)):** Rewards the detection of new active fire cells.
- **Monitoring reward (\(R_M\)):** Rewards improvements in the quality of monitoring already detected fire cells.

The reward function also includes penalties for false positive and false negative detections, drone losses, and unproductive actions (stagnation).

The overall objective is to encourage systematic area coverage, reliable fire detection, and continuous monitoring of wildfire activity.

# Wildfire swarm — v4 (fire spread from published simulators)

## What's new in v4

v3's maps, wind, smoke, drones, sensing, reward and baselines are unchanged. The **fire-spread rule
is now pluggable**, and three of the four engines come from open-source wildfire simulators that
were used in published papers. Their code is included and runs unmodified (see `THIRD_PARTY.md`).

| `--fire-model` | Source | Used in | Physics |
| --- | --- | --- | --- |
| `native` | this kit (identical to v3, checked on 40 missions) | – (same structure as Alexandridis et al. 2008) | 8-neighbour stochastic CA, exp(wind) × exp(slope) |
| `pyrorl` | PyroRL, Stanford SISL (JOSS 2024) | Julian & Kochenderfer, *JGCD* 2019: drones monitoring a wildfire with deep RL | 5×5 stochastic kernel ∝ 1/d², fuel countdown, wind |
| `haksar` | `rhaksar/simulators` LatticeForest | Haksar & Schwager, *IROS* 2018: deep RL for aerial firefighting robots | 4-neighbour Markov lattice, no wind or slope |
| `rothermel` | MITRE SimFire (Rothermel 1972, Anderson fuel models) | Tapley et al., *NeurIPS 2023 CCAI workshop* (SimFire + SimHarness) | physical rate of spread with fuel type, moisture, wind and slope |

The same seed gives the **same map, wind and ignition points** for every engine, so engines can be
compared mission by mission. Spot fires, new ignitions and smoke are kit features and work with
every engine. `RELATED_WORK.md` lists the papers (what they do, which fire model they use) and
gives a paragraph you can adapt for the report.

## How each simulator was brought in (and verified)

| Engine | What runs unchanged | What we added | Verification |
| --- | --- | --- | --- |
| `pyrorl` | `FireWorld.sample_fire_propogation()`, the 5×5 kernel and the wind transform | fuel = kit burn time per terrain; cells without fuel can't burn; kit's mean wind passed each step; its own random stream | `tests/test_fire_models.py`: wind direction, reproducibility |
| `haksar_ref` / `haksar` | `haksar_ref` builds the original `LatticeForest` and calls `update()`; `haksar` is the same Markov chain on arrays (faster) | α per cell from terrain flammability (forest = package default 0.2763), β = package default e^(−1/10) | fast vs original: same burnt-area distribution at steps 30/60/120 (KS test p = 0.72 / 0.72 / 0.82, 150 missions each) |
| `rothermel` | SimFire's `compute_rate_of_spread()` (the Rothermel equations), fuel presets, fuel constants | `RothermelGrid`: SimFire's `RothermelFireManager.update()` rewritten with arrays (no pygame, no Python 3.9 pin); terrain → fuel model mapping | `tests/validate_simfire_reference.py` runs SimFire's own manager next to ours: **identical fire map at every step, 8/8 missions** (6 map types, all difficulty levels, wind change half-way) |

**A bug we found in SimFire:** its slope term has the wrong sign, so a SimFire fire runs faster
*downhill* (with no wind, the rate of spread is 9.45 ft/min downhill and 0 uphill on a 14° slope). The adapter corrects this by
default without editing SimFire's code (it gives the function the slope direction rotated by 180°).
`SimFireRothermel(fix_slope_sign=False)` reproduces SimFire exactly. You can mention this in the
report; it shows the simulators were actually tested.

### Calibration (one number per engine)

Each engine has its own notion of a time step, so each one gets **a single time-scale parameter**.
Each one is set so that a medium fire grows at about the native speed (median over 12 missions, all
map types). The papers' own spread parameters are kept.

| Engine | Parameter | Value |
| --- | --- | --- |
| `pyrorl` | PyroRL steps per kit step | 0.3 |
| `haksar` | lattice steps per kit step | 0.6 |
| `rothermel` | SimFire `update_rate` (minutes per step) | 0.08 (= 4.8 s) |

Result (`python compare_simulators.py`, medium, area reached by fire in ha):

| Engine | t=50 | t=100 | t=200 | t=300 |
| --- | --- | --- | --- | --- |
| native | 1.5 | 5.5 | 13.2 | 17.6 |
| pyrorl | 2.2 | 6.4 | 12.3 | 13.6 |
| haksar | 1.4 | 4.9 | 16.1 | 22.8 |
| rothermel | 2.7 | 5.3 | 9.3 | 15.2 |

### First results across simulators

Baselines, 3 drones, 12 missions, all map types, medium (higher is better):

| Engine | Random | Lawnmower | Greedy |
| --- | --- | --- | --- |
| native | 3.8 | 20.5 | 52.2 |
| pyrorl | 2.5 | 17.9 | 47.6 |
| haksar | 5.9 | 21.6 | 40.6 |
| rothermel | 5.4 | 22.6 | 43.5 |

The ranking of the strategies is the same under all four fire models, but the gap between greedy and
lawnmower shrinks on the engines the greedy rule was not tuned on. That is the kind of effect the
PPO cross-simulator test is designed to measure.

A quick, small forecast-CNN run (40 training missions, 6 epochs) trained on native fires already
generalises poorly to `haksar` and `rothermel`: its IoU falls below the "fire stays where it is"
baseline there. Training on all engines is the obvious next experiment.

## Files

| File | What it does |
| --- | --- |
| `world.py` | Map generators, elevation, difficulty, wind, native fire spread, smoke; v4: `fire_model=` |
| `env.py` | Drones, sensing, battery, no-fly zones, team map, reward; v4: `fire_models=` (one or a list) |
| `fire_models/` | The engine adapters: `pyrorl_julian.py`, `haksar_lattice.py`, `simfire_rothermel.py` |
| `third_party/` | Unmodified code from PyroRL, rhaksar/simulators, SimFire (+ their licences) |
| `compare_simulators.py` | Side-by-side picture, growth curves, baseline table per engine |
| `tests/test_fire_models.py` | Wind/slope direction, Haksar fast = original, reproducibility, full episodes |
| `tests/validate_simfire_reference.py` | Our Rothermel engine vs SimFire's own code (needs a Python 3.9 env) |
| `baselines.py` | Random, lawnmower, greedy + `evaluate()`; `--fire-model` |
| `train_ppo.py` | PPO; `--fire-models` for training, final test on every engine (`cross_simulator`) |
| `forecast_test.py` | Fire forecast CNN; `--fire-model` for training data, `--test-fire-models` |
| `render.py`, `maps_gallery.py` | Video / pictures; `render.py --fire-model` |
| `jobs/train_gpu_allfire.slurm` | VSC job: train on all four engines, test on each |
| `RELATED_WORK.md`, `THIRD_PARTY.md` | Papers and simulators; what was copied from where |

## On your laptop

```bash
pip install torch gymnasium stable-baselines3 matplotlib pillow imageio-ffmpeg scipy
cd wildfire_kit_v4
python tests/test_fire_models.py                       # ~3 min, all checks should pass
python compare_simulators.py                           # ~4 min -> runs/compare/*.png
python baselines.py --drones 3 --episodes 6 --fire-model rothermel
python render.py --policy greedy --drones 3 --map mountain_valley --difficulty hard --fire-model rothermel --out mv_rothermel.mp4
python forecast_test.py --k 10 --fire-model native --test-fire-models native,pyrorl,haksar,rothermel
```

Optional, to re-check the SimFire equivalence yourself (SimFire needs Python 3.9):

```bash
uv venv -p 3.9 venv39 && VIRTUAL_ENV=venv39 uv pip install simfire "setuptools<70"
SDL_VIDEODRIVER=dummy venv39/bin/python tests/validate_simfire_reference.py
```

## On VSC

```bash
cd $VSC_DATA/dl-project
module purge
module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl
source venv-fire/bin/activate
pip install scipy                               # once (only the tests use it)
unzip wildfire_kit_v4.zip && cd wildfire_kit_v4
python train_ppo.py --steps 20000 --n-envs 8 --subproc --eval-episodes 3 --fire-models native,rothermel --out runs/smoke
sbatch jobs/train_gpu.slurm            # trains on native fire, tests on all four engines
sbatch jobs/train_gpu_allfire.slurm    # trains on all four engines (one per episode), tests on each
```

`results.json` now also has `cross_simulator`: score of every policy on each engine. A suggested main
table for the report: rows = trained on {native, all engines}, columns = tested on each engine.

## Things to say honestly in the report

- None of the engines has been validated against real fires here. Using them shows that the results
  do not depend on one home-made fire model and makes the work comparable to earlier papers.
- The time scale of each engine is calibrated (one number each, see above); everything else uses the
  published defaults, except for the terrain → fuel mapping and the adapter choices listed in each
  file's docstring.
- PyroRL and the Haksar lattice only support one uniform wind (or none); spatial wind variation
  only matters for `native` and `rothermel`.
- In `rothermel` houses do not burn (SimFire treats urban cells as non-burnable), but fire next to
  houses still counts as critical.
