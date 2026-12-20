import gymnasium as gym
import numpy as np
import pickle

class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat=3):
        super().__init__(env)
        self.repeat = repeat
    def step(self, action):
        total_r = 0.0
        for _ in range(self.repeat):
            obs, r, term, trunc, info = self.env.step(action)
            total_r += r
            if term or trunc:
                break
        return obs, total_r, term, trunc, info

with open("acrobot_q_learning.pkl", "rb") as f:
    model = pickle.load(f)

Q, BINS, LOW, HIGH, repeat = (
    model["Q"], model["BINS"], model["LOW"], model["HIGH"], model["repeat"]
)

def discretize(state):
    ratios = np.clip((state - LOW) / (HIGH - LOW), 0, 0.999999)
    return tuple((ratios * np.array(BINS)).astype(int))

env = ActionRepeat(gym.make("Acrobot-v1"), repeat=repeat)

N_EVAL = 1000
SEED_START = 10000
returns = []
for ep in range(N_EVAL):
    state, _ = env.reset(seed=SEED_START + ep)   # отложенные seed'ы
    s = discretize(state)
    total_r, done = 0.0, False
    while not done:
        a = int(np.argmax(Q[s]))
        next_state, r, term, trunc, _ = env.step(a)
        total_r += r
        s = discretize(next_state)
        done = term or trunc
    returns.append(total_r)

env.close()

print(f"Оценка на {N_EVAL} эпизодах (жадная политика):")
print(f"  Средний доход : {np.mean(returns):.2f} ± {np.std(returns):.2f}")
print(f"  Мин / макс    : {np.min(returns):.0f} / {np.max(returns):.0f}")