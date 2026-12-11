import os
import pandas as pd
from stable_baselines3 import PPO
from wrappers import PikaSingleAgentEnv
from reward_shaping import RallyRewardShaping, REWARD_CONFIG
from evaluate import evaluate

os.makedirs("results", exist_ok=True)
env = RallyRewardShaping(PikaSingleAgentEnv(), **REWARD_CONFIG["neutral"])
summary_rows, point_rows = [], []

for config in REWARD_CONFIG:
    for seed in [0, 1, 2]:
        model = PPO.load(f"models/{config}_seed{seed}/final")
        summary, games = evaluate(model, env, n_games=10, deterministic=True)   # 改 1
        summary_rows.append({"config": config, "seed": seed, **summary})
        for i, g in enumerate(games):
            for p in g["points"]:
                point_rows.append({"config": config, "seed": seed, "game": i, **p})
        print(config, seed, summary["win_rate"])

pd.DataFrame(summary_rows).to_csv("results/summary_det.csv", index=False)       # 改 2
pd.DataFrame(point_rows).to_csv("results/points_det.csv", index=False)          # 改 3