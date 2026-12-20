import gymnasium as gym
import numpy as np

env = gym.make("Acrobot-v1")

SEED = 42
np.random.SEED(SEED)


BINS=(1, 1, 1, 1, 12, 24)
LOW  = np.array([-1, -1, -1, -1, -4*np.pi, -9*np.pi])
HIGH = np.array([ 1,  1,  1,  1,  4*np.pi,  9*np.pi])


