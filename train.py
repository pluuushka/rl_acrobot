import gymnasium as gym
import numpy as np
import pickle
import random
import sys

SEED   = int(sys.argv[1])   if len(sys.argv) > 1 else 42
LAMBDA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.95

np.random.seed(SEED)
random.seed(SEED)

class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat=3):
        super().__init__(env); self.repeat = repeat
    def step(self, action):
        total_r = 0.0
        for _ in range(self.repeat):
            obs, r, term, trunc, info = self.env.step(action)
            total_r += r
            if term or trunc: break
        return obs, total_r, term, trunc, info

env = ActionRepeat(gym.make("Acrobot-v1"), repeat=3)

BINS = (2, 2, 2, 2, 16, 32)
LOW  = np.array([-1, -1, -1, -1, -4*np.pi, -9*np.pi])
HIGH = np.array([ 1,  1,  1,  1,  4*np.pi,  9*np.pi])

def discretize(state):
    ratios = np.clip((state - LOW) / (HIGH - LOW), 0, 0.999999)
    return tuple((ratios * np.array(BINS)).astype(int))

Q = np.zeros(BINS + (env.action_space.n,))
E = np.zeros_like(Q)

GAMMA = 1.0
N_EPISODES = 15000
MAX_STEPS  = 500
EPS_MIN    = 0.01

SNAPSHOT_SEEDS = list(range(3000, 3050))

def eval_greedy(Q_cur, seeds):
    rets = []
    for sd_seed in seeds:
        st, _ = env.reset(seed=sd_seed); sd = discretize(st)
        rr, done = 0.0, False
        while not done:
            aa = int(np.argmax(Q_cur[sd]))
            st, r, term, trunc, _ = env.step(aa)
            rr += r; sd = discretize(st); done = term or trunc
        rets.append(rr)
    return float(np.mean(rets))

episode_returns = []
best_greedy = eval_greedy(Q, SNAPSHOT_SEEDS)   # нулевая Q в пуле
best_Q = Q.copy()
print(f"[SEED={SEED} LAMBDA={LAMBDA}] initial greedy(50 фикс.) = {best_greedy:.1f}")

for ep in range(N_EPISODES):
    if ep == 0:
        state, _ = env.reset(seed=SEED)
    else:
        state, _ = env.reset()
    s = discretize(state)

    eps   = max(EPS_MIN, 1.0 * (0.9995 ** ep))
    alpha = max(0.02, 0.1 / (1.0 + ep / 5000.0))

    E[:] = 0.0
    ep_return = 0.0
    a = env.action_space.sample() if np.random.random() < eps else int(np.argmax(Q[s]))

    for t in range(MAX_STEPS):
        next_state, r, term, trunc, _ = env.step(a)
        s2 = discretize(next_state)
        ep_return += r
        if term or trunc:
            delta = r - Q[s][a]; E[s][a] = 1.0
            Q += alpha * delta * E
            break
        a2 = env.action_space.sample() if np.random.random() < eps else int(np.argmax(Q[s2]))
        delta = r + GAMMA * Q[s2][a2] - Q[s][a]
        E[s][a] = 1.0
        Q += alpha * delta * E
        E *= GAMMA * LAMBDA
        s, a = s2, a2

    episode_returns.append(ep_return)

    if (ep + 1) % 1000 == 0:
        print(f"Эпизод {ep+1:5d} | ср. доход = {np.mean(episode_returns[-1000:]):7.1f} | eps={eps:.4f} | alpha={alpha:.4f}")
        gm = eval_greedy(Q, SNAPSHOT_SEEDS)
        print(f"   [greedy 50 фикс.] {gm:.1f}")
        if gm > best_greedy:
            best_greedy = gm
            best_Q = Q.copy()

env.close()

fname = f"acrobot_seed{SEED}_lambda{LAMBDA}.pkl"
with open(fname, "wb") as f:
    pickle.dump({"Q": best_Q, "BINS": BINS, "LOW": LOW, "HIGH": HIGH, "repeat": 3}, f)
print(f"Сохранено: {fname}  (greedy ≈ {best_greedy:.1f})")