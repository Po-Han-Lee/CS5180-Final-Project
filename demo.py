import argparse, time
import numpy as np
import pygame
from stable_baselines3 import PPO
from pikazoo import pikazoo_v0

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--deterministic", action="store_true")
args = parser.parse_args()

model = PPO.load(f"models/{args.model}/final")
env = pikazoo_v0.env(is_player2_computer=True, render_mode="human")
fps = env.metadata.get("render_fps", 30)

obs, infos = env.reset()
while env.agents:
    action, _ = model.predict(obs["player_1"].astype(np.int32),
                              deterministic=args.deterministic)
    obs, rewards, terms, truncs, infos = env.step({"player_1": int(action), "player_2": 0})
    env.render()
    pygame.event.pump()
    time.sleep(1 / fps)

print("Final score:", infos["player_1"]["score"])
time.sleep(3)
env.close()