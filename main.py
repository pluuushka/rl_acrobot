import pickle

import gymnasium as gym
import numpy as np


SEED = 42
np.random.seed(SEED)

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

env = ActionRepeat(gym.make("Acrobot-v1"), repeat=3)


BINS=(1, 1, 1, 1, 12, 24)
LOW  = np.array([-1, -1, -1, -1, -4*np.pi, -9*np.pi])
HIGH = np.array([ 1,  1,  1,  1,  4*np.pi,  9*np.pi])

def descritize(state): #  function for bins
    ratios = np.clip((state - LOW) / (HIGH - LOW), 0, 0.999999)
    return tuple((ratios * np.array(BINS)).astype(int))

Q= np.zeros(BINS + (env.action_space.n,))
GAMMA = 0.99
N_EPISODES = 6000
MAX_STEPS = 500
EPS_MIN = 0.01

total_updates = 0
episode_returns = []

for ep in range(N_EPISODES):

    if ep == 0:
        state, _ = env.reset(seed=SEED)
    else:
        state, _ = env.reset()

    s = descritize(state)

    eps = max(EPS_MIN, 1.0 * (0.999 ** ep)) # eps decrease
    ep_return = 0.0

    for t in range(MAX_STEPS):
        # поведенческаяя стратегия (эбселен-жадная)
        if np.random.random() < eps:
            a = env.action_space.sample()
        else:
            a = int(np.argmax(Q[s]))

        next_state, r, term, trunc, _ = env.step(a)
        s2 = descritize(next_state)
        ep_return += r

        # alpha убывает по Роббинсу-Монро
        total_updates += 1
        alpha = max(0.01, 1.0 / (total_updates ** 0.6))

        max_next = np.max(Q[s2]) if not (term or trunc) else 0.0
        Q[s][a] += alpha * (r + GAMMA * max_next - Q[s][a])

        s = s2
        if term or trunc:
            break

    episode_returns.append(ep_return)

    if (ep + 1) % 500 == 0:
        avg = np.mean(episode_returns[-500:])
        print(f"Эпизод {ep + 1:4d} | средний доход за 500 эп. = {avg:7.1f} | eps = {eps:.4f}")

env.close()
with open("acrobot_q_learning.pkl", "wb") as f:
    pickle.dump({"Q": Q, "BINS": BINS, "LOW": LOW, "HIGH": HIGH, "repeat": 3}, f)

print("\nМодель сохранена в acrobot_q_learning.pkl")
print(f"Форма Q: {Q.shape}")


