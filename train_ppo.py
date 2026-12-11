import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from wrappers import PikaSingleAgentEnv
from reward_shaping import RallyRewardShaping, REWARD_CONFIG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(REWARD_CONFIG))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    args = parser.parse_args()

    run_name = f"{args.config}_seed{args.seed}"
    os.makedirs("logs", exist_ok=True)

    env = PikaSingleAgentEnv()
    env = Monitor(env, filename=f"logs/{run_name}")
    env = RallyRewardShaping(env, **REWARD_CONFIG[args.config])

    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1)

    checkpoint = CheckpointCallback(save_freq=250_000, save_path=f"models/{run_name}", name_prefix="ppo")

    model.learn(total_timesteps=args.timesteps, callback=checkpoint)
    model.save(f"models/{run_name}/final")

if __name__ == "__main__":
    main()