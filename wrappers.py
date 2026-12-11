import numpy as np
import gymnasium as gym
from pikazoo import pikazoo_v0

class PikaSingleAgentEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.env = pikazoo_v0.env(is_player2_computer=True)
        self.observation_space = self.env.observation_space("player_1")
        self.action_space = self.env.action_space("player_1")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed)
        return obs["player_1"].astype(np.int32), info["player_1"]

    def step(self, action):
        actions = {"player_1": int(action), "player_2": 0}
        obs, reward, terminated, truncated, info = self.env.step(actions)
        return obs["player_1"].astype(np.int32), reward["player_1"], terminated["player_1"], truncated["player_1"], info["player_1"]