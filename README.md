# RL-OppOM

Source code for coordinated wind-turbine power derating and maintenance.
Python 3.12. From this directory run:

    python -m pip install numpy pandas matplotlib torch
    python train.py --smoke
    python train.py --out results/run42
    python baselines.py --env rl_env.py --outdir results/rules

The smoke test runs one short update. Full training uses seed 42 and up to 1200 updates. Add --device cuda for GPU training. Use a new output directory for each run.
The environment generates synthetic wind inputs. No pretrained weights, measured SCADA data or published results are bundled. Retraining can differ across platforms.
The rule baselines include periodic inspection charges. The learned controller has no separate periodic inspection charge. Training rewards and internal scores are distinct from lifecycle net profit.
