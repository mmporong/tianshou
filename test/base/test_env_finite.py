# see issue #322 for detail

from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from tianshou.algorithm.algorithm_base import Policy
from tianshou.data import Batch, Collector, CollectStats
from tianshou.data.types import (
    ActBatchProtocol,
    BatchProtocol,
    ObsBatchProtocol,
)
from tianshou.env import BaseVectorEnv, DummyVectorEnv, SubprocVectorEnv
from tianshou.env.utils import gym_new_venv_step_type


class DummyDataset(Dataset):
    def __init__(self, length: int) -> None:
        self.length = length
        self.episodes = [3 * i % 5 + 1 for i in range(self.length)]

    def __getitem__(self, index: int) -> tuple[int, int]:
        assert 0 <= index < self.length
        return index, self.episodes[index]

    def __len__(self) -> int:
        return self.length


class FiniteEnv(gym.Env):
    action_space = gym.spaces.Discrete(2)

    def __init__(self, dataset: Dataset, num_replicas: int | None, rank: int | None) -> None:
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.loader = DataLoader(
            dataset,
            sampler=DistributedSampler(dataset, num_replicas, rank),
            batch_size=None,
        )
        self.iterator: Iterator | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if self.iterator is None:
            self.iterator = iter(self.loader)
        try:
            self.current_sample, self.step_count = next(self.iterator)
            self.current_step = 0
            return self.current_sample, {}
        except StopIteration:
            self.iterator = None
            return 0, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        if self.iterator is None:
            # This worker has exhausted its shard. Wait for the others without logging a sample.
            return 0, 0.0, False, False, {}
        self.current_step += 1
        assert self.current_step <= self.step_count
        return (
            0,
            1.0,
            self.current_step >= self.step_count,
            False,
            {"sample": self.current_sample, "action": action, "metric": 2.0},
        )


class FiniteVectorEnv(BaseVectorEnv):
    tracker: "MetricTracker"

    def step(
        self,
        action: np.ndarray | torch.Tensor | None,
        id: int | list[int] | np.ndarray | None = None,
    ) -> gym_new_venv_step_type:
        result = super().step(action, id)
        _, rew, terminated, truncated, info = result
        if "sample" not in info:
            raise StopIteration
        active = rew != 0
        for sample, done in zip(
            info["sample"][active], (terminated | truncated)[active], strict=True
        ):
            self.tracker.log(sample, done)
        return result


class FiniteDummyVectorEnv(FiniteVectorEnv, DummyVectorEnv):
    pass


class FiniteSubprocVectorEnv(FiniteVectorEnv, SubprocVectorEnv):
    pass


class DummyPolicy(Policy):
    def __init__(self) -> None:
        super().__init__(action_space=Box(-1, 1, (1,)))

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | None = None,
        **kwargs: Any,
    ) -> ActBatchProtocol:
        return cast(ActBatchProtocol, Batch(act=np.stack([1] * len(batch))))


def _finite_env_factory(dataset: Dataset, num_replicas: int, rank: int) -> Callable[[], FiniteEnv]:
    return lambda: FiniteEnv(dataset, num_replicas, rank)


class MetricTracker:
    def __init__(self) -> None:
        self.counter: Counter = Counter()
        self.finished: set[int] = set()

    def log(self, index: int, done: bool) -> None:
        if done:
            assert index not in self.finished
            self.finished.add(index)
        self.counter[index] += 1

    def validate(self) -> None:
        assert len(self.finished) == 100
        for k, v in self.counter.items():
            assert v == k * 3 % 5 + 1


@pytest.mark.parametrize("env_cls", [FiniteDummyVectorEnv, FiniteSubprocVectorEnv])
def test_finite_vector_env(env_cls: type[FiniteDummyVectorEnv | FiniteSubprocVectorEnv]) -> None:
    dataset = DummyDataset(100)
    envs = env_cls([_finite_env_factory(dataset, 5, i) for i in range(5)])
    collector = Collector[CollectStats](DummyPolicy(), envs, exploration_noise=True)
    try:
        for _ in range(3):
            envs.tracker = MetricTracker()
            collector.reset()
            with pytest.raises(StopIteration):
                collector.collect(n_step=5 * 5 * len(dataset))
            envs.tracker.validate()
    finally:
        collector.close()
