import numpy as np

def play_game(model, env, deterministic=False):
    obs, info = env.reset()
    points = []
    xs = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        xs.append(obs[0])
        if "raw_reward" in info:
            points.append({
                "rally_steps": info["rally_steps"],
                "raw_reward": info["raw_reward"],
                "spike": obs[34],
            })
    return {"score": list(info["score"]), "points": points, "mean_x": np.mean(xs)}

def evaluate(model, env, n_games=100, deterministic=False):
    games = [play_game(model, env, deterministic=deterministic) for _ in range(n_games)]

    my_scores  = [g["score"][0] for g in games]
    opp_scores = [g["score"][1] for g in games]
    wins = [s > o for s, o in zip(my_scores, opp_scores)]

    all_points  = [p for g in games for p in g["points"]]
    won_points  = [p for p in all_points if p["raw_reward"] == 1]

    summary = {
        "win_rate": np.mean(wins),
        "avg_score": np.mean(my_scores),
        "avg_conceded": np.mean(opp_scores),
        "avg_rally": np.mean([p["rally_steps"] for p in all_points]),
        "spike_score_rate": np.mean([p["spike"] for p in won_points]) if won_points else 0.0,
        "mean_x": np.mean([g["mean_x"] for g in games]),
    }
    return summary, games

if __name__ == "__main__":
    import os
    import pandas as pd
    from stable_baselines3 import PPO
    from wrappers import PikaSingleAgentEnv
    from reward_shaping import RallyRewardShaping, REWARD_CONFIG

    os.makedirs("results", exist_ok=True)
    env = RallyRewardShaping(PikaSingleAgentEnv(), **REWARD_CONFIG["neutral"])
    summary_rows, point_rows = [], []

    for config in REWARD_CONFIG:
        for seed in [0, 1, 2]:
            model = PPO.load(f"models/{config}_seed{seed}/final")
            summary, games = evaluate(model, env, n_games=100)
            summary_rows.append({"config": config, "seed": seed, **summary})
            for i, g in enumerate(games):
                for p in g["points"]:
                    point_rows.append({"config": config, "seed": seed, "game": i, **p})
            print(config, seed, summary["win_rate"])

    pd.DataFrame(summary_rows).to_csv("results/summary.csv", index=False)
    pd.DataFrame(point_rows).to_csv("results/points.csv", index=False)