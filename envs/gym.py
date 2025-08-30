from typing import Tuple
import gymnasium as gym

import numpy as np
import cv2


class GymEnv(gym.Env):

    def __init__(
        self,
        task_name,
        img_size: Tuple[int, int] = (64, 64),
        seed: int = 42,
    ):
        assert img_size[0] == img_size[1]
        self._img_size = img_size + (3,)
        domain, action_type, task = task_name.split("_", 2)
        self._domain = domain
        self._action_type = action_type
        if domain == "vision":
            self._env = gym.make(task, render_mode="rgb_array")
            self._env = gym.wrappers.AddRenderObservation(
                self._env, render_key="image", render_only=True
            )
        else:
            self._env = gym.make(task)
        self._env.reset(seed=seed)
        self._env.action_space.seed(seed)

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def observation_space(self):
        if self._domain == "vision":
            return gym.spaces.Dict(
                {"image": gym.spaces.Box(0, 255, self._img_size, np.uint8)}
            )
        else:
            return self._env.observation_space

    def step(self, action):
        if self._action_type == "discrete":
            if len(action.shape) >= 1:
                action = np.argmax(action)  # one hot

        obs, reward, terminated, truncated, info = self._env.step(action)

        if self._domain == "vision":
            obs = cv2.resize(obs, self._img_size[:-1], interpolation=cv2.INTER_AREA)
            obs_key = "image"
        else:
            obs_key = "vec_obs"
        return (
            {
                obs_key: obs,
                "is_terminal": terminated,
                "is_first": False,
                "reward": reward,
                "is_last": terminated or truncated,
            },
            reward,
            terminated or truncated,
            info,
        )

    def reset(self, seed=None, **kwargs):
        obs, info = self._env.reset()
        if self._domain == "vision":
            obs = cv2.resize(obs, self._img_size[:-1], interpolation=cv2.INTER_AREA)
            obs_key = "image"
        else:
            obs_key = "vec_obs"
        return (
            {
                obs_key: obs,
                "is_terminal": False,
                "is_first": True,
                "reward": 0.0,
                "is_last": False,
            },
            0.0,
            False,
            {},
        )
