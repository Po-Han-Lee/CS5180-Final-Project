import gymnasium as gym

def reward_shaping(r, step ,score_weight, penalty_weight, score_decay, penalty_decay):
    if r > 0:
        return r * score_weight * score_decay**step
    if r < 0:
        return r * penalty_weight * penalty_decay**step
    return r

REWARD_CONFIG = {
    "neutral":  dict(score_weight=1.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=1.0),
    "aggr_w1": dict(score_weight=2.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=1.0),
    "aggr_w2": dict(score_weight=4.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=1.0),
    "aggr_w3": dict(score_weight=8.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=1.0),
    "aggr_d1": dict(score_weight=1.0, penalty_weight=1.0, score_decay=0.995, penalty_decay=1.0),
    "aggr_d2": dict(score_weight=1.0, penalty_weight=1.0, score_decay=0.99, penalty_decay=1.0),
    "aggr_d3": dict(score_weight=1.0, penalty_weight=1.0, score_decay=0.98, penalty_decay=1.0),
    "cons_w1": dict(score_weight=1.0, penalty_weight=2.0, score_decay=1.0, penalty_decay=1.0),
    "cons_w2": dict(score_weight=1.0, penalty_weight=4.0, score_decay=1.0, penalty_decay=1.0),
    "cons_w3": dict(score_weight=1.0, penalty_weight=8.0, score_decay=1.0, penalty_decay=1.0),
    "cons_d1": dict(score_weight=1.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=0.995),
    "cons_d2": dict(score_weight=1.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=0.99),
    "cons_d3": dict(score_weight=1.0, penalty_weight=1.0, score_decay=1.0, penalty_decay=0.98),
}
class RallyRewardShaping(gym.Wrapper):
    def __init__(self, env, **config):
        super().__init__(env)
        self.config = config
        self.rally_steps = 0

    def reset(self, **kwargs):
        self.rally_steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self.rally_steps += 1
        new_r = reward_shaping(r, self.rally_steps, **self.config)
        if r != 0:
            info["rally_steps"] = self.rally_steps
            info["raw_reward"] = r
            self.rally_steps = 0
        return obs, new_r, terminated, truncated, info