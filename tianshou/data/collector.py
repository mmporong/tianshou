import logging
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, Optional, Protocol, Self, TypedDict, TypeVar, cast

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical, Distribution, Independent, Normal

from tianshou.algorithm import Algorithm
from tianshou.algorithm.algorithm_base import Policy, episode_mc_return_to_go
from tianshou.config import ENABLE_VALIDATION
from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    ReplayBuffer,
    ReplayBufferManager,
    SequenceSummaryStats,
    VectorReplayBuffer,
    to_numpy,
)
from tianshou.data.batch import alloc_by_keys_diff
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.data.stats import compute_dim_to_summary_stats
from tianshou.data.types import ObsBatchProtocol, RolloutBatchProtocol
from tianshou.env import BaseVectorEnv, DummyVectorEnv
from tianshou.utils.determinism import TraceLogger
from tianshou.utils.print import DataclassPPrintMixin
from tianshou.utils.torch_utils import torch_train_mode

log = logging.getLogger(__name__)

DEFAULT_BUFFER_MAXSIZE = int(1e4)


class CollectActionBatchProtocol(Protocol):
    """A protocol for results of computing actions from a batch of observations within a single collect step.

    All fields all have length R (the dist is a Distribution of batch size R),
    where R is the number of ready envs.
    """

    act: np.ndarray | torch.Tensor
    act_normalized: np.ndarray | torch.Tensor
    policy_entry: Batch
    dist: Distribution | None
    hidden_state: np.ndarray | torch.Tensor | Batch | None


class CollectStepBatchProtocol(RolloutBatchProtocol):
    """A batch of steps collected from a single collect step from multiple envs in parallel.

    All fields have length R (the dist is a Distribution of batch size R), where R is the number of ready envs.
    This is essentially the response of the vectorized environment to making a step
    with :class:`CollectActionBatchProtocol`.
    """

    dist: Distribution | None


class EpisodeBatchProtocol(RolloutBatchProtocol):
    """Marker interface for a batch containing a single episode.

    Instances are created by retrieving an episode from the buffer when the :class:`Collector` encounters
    `done=True`.
    """


def get_stddev_from_dist(dist: Distribution) -> torch.Tensor:
    """Return the standard deviation of the given distribution.

    Same as `dist.stddev` for all distributions except `Categorical`, where it is computed
    by assuming that the output values 0, ..., K have the corresponding numerical meaning.
    See `here <https://discuss.pytorch.org/t/pytorch-distribution-mean-returns-nan/61978/9>`_
    for a discussion on `stddev` and `mean` of `Categorical`.
    """
    if isinstance(dist, Categorical):
        # torch doesn't implement stddev for Categorical, so we compute it ourselves
        probs = torch.atleast_2d(dist.probs)
        n_actions = probs.shape[-1]
        possible_actions = torch.arange(n_actions, device=dist.probs.device).float()

        mean = torch.sum(probs * possible_actions, dim=1)
        var = torch.sum(probs * (possible_actions - mean.unsqueeze(1)) ** 2, dim=1)
        stddev = torch.sqrt(var)
        if len(dist.batch_shape) == 0:
            return stddev
        return torch.atleast_2d(stddev).T

    return dist.stddev if dist is not None else torch.tensor([])


@dataclass(kw_only=True)
class CollectStatsBase(DataclassPPrintMixin):
    """The most basic stats, often used for offline learning."""

    n_collected_episodes: int = 0
    """The number of collected episodes."""
    n_collected_steps: int = 0
    """The number of collected steps."""


@dataclass(kw_only=True)
class CollectStats(CollectStatsBase):
    """Statistics of a collection.

    Override the update methods to record additional metrics. The collector always
    supplies the step count, episode lengths and returns before summarizing them.
    """

    collect_time: float = 0.0
    """The time for collecting transitions."""
    collect_speed: float = 0.0
    """The speed of collecting (env_step per second)."""
    returns: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    """The collected episode returns."""
    returns_stat: SequenceSummaryStats | None = None
    """Stats of the collected returns."""
    lens: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    """The collected episode lengths."""
    lens_stat: SequenceSummaryStats | None = None
    """Stats of the collected episode lengths."""
    pred_dist_std_array: np.ndarray | None = None
    """The standard deviations of the predicted distributions."""
    pred_dist_std_array_stat: dict[int, SequenceSummaryStats] | None = None
    """Stats of the standard deviations of the predicted distributions (maps action dim to stats)"""

    @classmethod
    def with_autogenerated_stats(
        cls,
        returns: np.ndarray,
        lens: np.ndarray,
        n_collected_episodes: int = 0,
        n_collected_steps: int = 0,
        collect_time: float = 0.0,
        collect_speed: float = 0.0,
    ) -> Self:
        """Return a new instance with the stats autogenerated from the given lists."""
        returns_stat = SequenceSummaryStats.from_sequence(returns) if returns.size > 0 else None
        lens_stat = SequenceSummaryStats.from_sequence(lens) if lens.size > 0 else None
        return cls(
            n_collected_episodes=n_collected_episodes,
            n_collected_steps=n_collected_steps,
            collect_time=collect_time,
            collect_speed=collect_speed,
            returns=returns,
            returns_stat=returns_stat,
            lens=np.array(lens, int),
            lens_stat=lens_stat,
        )

    def update_at_step_batch(
        self,
        step_batch: CollectStepBatchProtocol,
        refresh_sequence_stats: bool = False,
    ) -> None:
        self.n_collected_steps += len(step_batch)
        dist = step_batch.dist
        action_std: torch.Tensor | None = None

        if dist is not None:
            action_std = np.atleast_2d(to_numpy(get_stddev_from_dist(dist)))

            if self.pred_dist_std_array is None:
                self.pred_dist_std_array = np.atleast_2d(to_numpy(action_std))
            else:
                self.pred_dist_std_array = np.concatenate(
                    (self.pred_dist_std_array, np.atleast_2d(to_numpy(action_std))),
                )
        if refresh_sequence_stats:
            self.refresh_std_array_stats()

    def update_at_episode_done(self, episode_lens: np.ndarray, episode_returns: np.ndarray) -> None:
        """Observe the episodes completed by one vector step."""

    def set_collect_time(self, collect_time: float, update_collect_speed: bool = True) -> None:
        if collect_time < 0:
            raise ValueError(f"Collect time should be non-negative, but got {collect_time=}.")

        self.collect_time = collect_time
        if update_collect_speed:
            if collect_time == 0:
                log.error(
                    "Collect time is 0, setting collect speed to 0. Did you make a rounding error?",
                )
                self.collect_speed = 0.0
            else:
                self.collect_speed = self.n_collected_steps / collect_time

    def refresh_return_stats(self) -> None:
        if self.returns.size > 0:
            self.returns_stat = SequenceSummaryStats.from_sequence(self.returns)
        else:
            self.returns_stat = None

    def refresh_len_stats(self) -> None:
        if self.lens.size > 0:
            self.lens_stat = SequenceSummaryStats.from_sequence(self.lens)
        else:
            self.lens_stat = None

    def refresh_std_array_stats(self) -> None:
        if self.pred_dist_std_array is not None and self.pred_dist_std_array.size > 0:
            # need to use .T because action dim supposed to be the first axis in compute_dim_to_summary_stats
            self.pred_dist_std_array_stat = compute_dim_to_summary_stats(self.pred_dist_std_array.T)
        else:
            self.pred_dist_std_array_stat = None

    def refresh_all_sequence_stats(self) -> None:
        self.refresh_return_stats()
        self.refresh_len_stats()
        self.refresh_std_array_stats()


TCollectStats = TypeVar("TCollectStats", bound=CollectStats)


def _assign_rows(target: Batch, indices: np.ndarray, rows: Batch, size: int) -> None:
    """Allocate new columns and let Batch clear missing fields in the replaced rows."""
    alloc_by_keys_diff(target, rows, size, stack=False)
    target[indices] = rows


class BaseCollector(Generic[TCollectStats], ABC):
    """Used to collect data from a vector environment into a buffer using a given policy.

    .. note::

        Please make sure the given environment has a time limitation if using `n_episode`
        collect option.

    .. note::

        In past versions of Tianshou, the replay buffer passed to `__init__`
        was automatically reset. This is not done in the current implementation.
    """

    def __init__(
        self,
        policy: Policy | Algorithm,
        env: BaseVectorEnv | gym.Env,
        buffer: ReplayBuffer | None = None,
        exploration_noise: bool = False,
        # The typing is correct, there's a bug in mypy, see https://github.com/python/mypy/issues/3737
        collect_stats_class: type[TCollectStats] = CollectStats,  # type: ignore[assignment]
        raise_on_nan_in_buffer: bool = ENABLE_VALIDATION,
    ) -> None:
        """
        :param policy: a tianshou policy, each :class:`BasePolicy` is capable of computing a batch
            of actions from a batch of observations.
        :param env: a ``gymnasium.Env`` environment or a vectorized instance of the
            :class:`~tianshou.env.BaseVectorEnv` class. The latter is strongly recommended, as with
            a gymnasium env the collection will not happen in parallel (a `DummyVectorEnv`
            will be constructed internally from the passed env)
        :param buffer: an instance of the :class:`~tianshou.data.ReplayBuffer` class.
            If set to None, will instantiate a :class:`~tianshou.data.VectorReplayBuffer`
            of size :data:`DEFAULT_BUFFER_MAXSIZE` * (number of envs)
            as the default buffer.
        :param exploration_noise: whether to call ``policy.add_exploration_noise(act, batch)``
            on policy actions. The collector stores the resulting actions in the replay
            buffer and sends their mapped values to the environment.
        :param raise_on_nan_in_buffer: whether to raise a `RuntimeError` if NaNs are found in the buffer after
            a collection step. Especially useful when episode-level hooks are passed for making
            sure that nothing is broken during the collection. Consider setting to False if
            the NaN-check becomes a bottleneck.
        :param collect_stats_class: the class to use for collecting statistics. Allows customizing
            the stats collection logic by passing a subclass of :class:`CollectStats`. Changing
            this is rarely necessary and is mainly done by "power users".
        """
        if isinstance(env, gym.Env) and not hasattr(env, "__len__"):
            warnings.warn("Single environment detected, wrap to DummyVectorEnv.")
            # Unfortunately, mypy seems to ignore the isinstance in lambda, maybe a bug in mypy
            env = DummyVectorEnv([lambda: env])  # type: ignore

        if buffer is None:
            buffer = VectorReplayBuffer(DEFAULT_BUFFER_MAXSIZE * len(env), len(env))

        self.buffer: ReplayBuffer | ReplayBufferManager = buffer
        self.raise_on_nan_in_buffer = raise_on_nan_in_buffer
        self.policy = policy.policy if isinstance(policy, Algorithm) else policy
        self.env = cast(BaseVectorEnv, env)
        self.exploration_noise = exploration_noise
        self.collect_step, self.collect_episode, self.collect_time = 0, 0, 0.0

        space = self.env.action_space
        self._action_space = [space] * self.env_num if isinstance(space, gym.Space) else space
        self._ready: Batch | None = None
        self._pending: Batch | None = None

        self._validate_buffer()
        self.collect_stats_class = collect_stats_class

    def _validate_buffer(self) -> None:
        buf = self.buffer
        # TODO: a bit weird but true - all VectorReplayBuffers inherit from ReplayBufferManager.
        #  We should probably rename the manager
        if isinstance(buf, ReplayBufferManager) and buf.buffer_num < self.env_num:
            raise ValueError(
                f"Buffer has only {buf.buffer_num} buffers, but at least {self.env_num=} are needed.",
            )
        if isinstance(buf, CachedReplayBuffer) and buf.cached_buffer_num < self.env_num:
            raise ValueError(
                f"Buffer has only {buf.cached_buffer_num} cached buffers, but at least {self.env_num=} are needed.",
            )
        # Non-VectorReplayBuffer. TODO: probably shouldn't rely on isinstance
        if not isinstance(buf, ReplayBufferManager):
            if buf.maxsize == 0:
                raise ValueError("Buffer maxsize should be greater than 0.")
            if self.env_num > 1:
                raise ValueError(
                    f"Cannot use {type(buf).__name__} to collect from multiple envs ({self.env_num=}). "
                    f"Please use the corresponding VectorReplayBuffer instead.",
                )

    @property
    def env_num(self) -> int:
        return len(self.env)

    @property
    def is_initialized(self) -> bool:
        """Whether collection can continue with the current environment state."""
        return self._ready is not None

    @property
    def action_space(self) -> list[gym.Space]:
        return self._action_space

    def close(self) -> None:
        """Close the collector and the environment."""
        self.env.close()
        self._ready = None
        self._pending = None

    def reset(
        self,
        reset_buffer: bool = True,
        reset_stats: bool = True,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset all workers. Only an explicit buffer reset may discard stored episodes."""
        if not reset_buffer and len(self.buffer) and self.buffer.unfinished_index().size:
            raise ValueError(
                "Cannot reset environments with unfinished episodes in replay. "
                "Continue collecting or call reset() to discard the buffer."
            )
        obs, info = self.env.reset(**(gym_reset_kwargs or {}))
        if len(info["env_id"]) != self.env_num:
            raise ValueError(
                "A full reset must return one row per environment; partial initial batches are unsupported."
            )
        self._ready = Batch(obs=obs, info=info)
        if self._pending is not None:
            self._pending = Batch()
        if reset_buffer:
            self.reset_buffer()
        else:
            # An idle worker can retain episode counters even after others have added data.
            buffers: Iterable[ReplayBuffer] = (self.buffer,)
            if isinstance(self.buffer, ReplayBufferManager):
                buffers = self.buffer.buffers
            for buf in buffers:
                if not len(buf):
                    buf.reset()
        if reset_stats:
            self.reset_stat()
        return obs, info

    def reset_stat(self) -> None:
        """Reset the statistic variables."""
        self.collect_step, self.collect_episode, self.collect_time = 0, 0, 0.0

    def reset_buffer(self, keep_statistics: bool = False) -> None:
        """Reset the data buffer."""
        self.buffer.reset(keep_statistics=keep_statistics)

    def reset_env(
        self,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset workers without discarding replay or collector statistics."""
        return self.reset(reset_buffer=False, reset_stats=False, gym_reset_kwargs=gym_reset_kwargs)

    def validate_training_data(self) -> None:
        """Check training fields, not optional environment metadata."""
        data = self.buffer[:]
        data.pop("info", None)
        if data.hasnull():
            raise MalformedBufferError(
                f"Nulls in training data: {data.isnull().apply_values_transform(np.sum)}"
            )

    @abstractmethod
    def _collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        random: bool = False,
        render: float | None = None,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> TCollectStats:
        pass

    def collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        random: bool = False,
        render: float | None = None,
        reset_before_collect: bool = False,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> TCollectStats:
        """Collect the specified number of steps or episodes to the buffer.

        .. note::

            One and only one collection specification is permitted, either
            ``n_step`` or ``n_episode``.

        Synchronous episode collection retires workers as they finish so that
        exactly ``n_episode`` episodes are collected. Asynchronous batches may overshoot.

        :param n_step: how many steps to collect.
        :param n_episode: how many episodes to collect.
        :param random: whether to sample randomly from the action space instead of using the policy for collecting data.
        :param render: the sleep time between rendering consecutive frames.
        :param reset_before_collect: reset workers and statistics but keep replay. If a
            stored episode is incomplete, continue it or explicitly call ``reset()`` instead.
        :param gym_reset_kwargs: arguments for environment resets during collection.


        :return: The collected stats
        """
        if (n_step is None) == (n_episode is None) or (n_step or n_episode or 0) <= 0:
            raise ValueError("Specify exactly one positive n_step or n_episode.")
        if self._pending is None and self.env.is_async:
            raise ValueError("Use AsyncCollector with an asynchronous vector environment.")
        if n_step and n_step % self.env_num:
            warnings.warn(
                f"{n_step=} is not a multiple of {self.env_num=}; extra steps may be collected."
            )
        if reset_before_collect:
            self.reset(reset_buffer=False, gym_reset_kwargs=gym_reset_kwargs)

        # Use a monotonic clock so elapsed-time measurement is immune to wall-clock adjustments.
        pre_collect_time = time.monotonic()
        with torch_train_mode(self.policy, enabled=False):
            collect_stats = self._collect(
                n_step=n_step,
                n_episode=n_episode,
                random=random,
                render=render,
                gym_reset_kwargs=gym_reset_kwargs,
            )
        collect_time = time.monotonic() - pre_collect_time
        collect_stats.set_collect_time(collect_time, update_collect_speed=True)
        collect_stats.refresh_all_sequence_stats()

        self.collect_step += collect_stats.n_collected_steps
        self.collect_episode += collect_stats.n_collected_episodes
        self.collect_time += collect_time
        if self.raise_on_nan_in_buffer:
            self.validate_training_data()
        return collect_stats


class Collector(BaseCollector[TCollectStats]):
    """Collect transitions in worker batches, storing terminal steps before resetting workers.

    Step hooks run on the ordered policy output and rollout. An episode hook may
    read a whole episode if it fits in replay, and may add fields in episode mode.
    """

    def __init__(
        self,
        policy: Policy | Algorithm,
        env: gym.Env | BaseVectorEnv,
        buffer: ReplayBuffer | None = None,
        exploration_noise: bool = False,
        on_episode_done_hook: Optional["EpisodeRolloutHookProtocol"] = None,
        on_step_hook: Optional["StepHookProtocol"] = None,
        raise_on_nan_in_buffer: bool = ENABLE_VALIDATION,
        collect_stats_class: type[TCollectStats] = CollectStats,  # type: ignore[assignment]
    ) -> None:
        super().__init__(
            policy,
            env,
            buffer,
            exploration_noise=exploration_noise,
            collect_stats_class=collect_stats_class,
            raise_on_nan_in_buffer=raise_on_nan_in_buffer,
        )
        self._on_step_hook = on_step_hook
        self._on_episode_done_hook = on_episode_done_hook

    def set_on_episode_done_hook(self, hook: Optional["EpisodeRolloutHookProtocol"]) -> None:
        self._on_episode_done_hook = hook

    def set_on_step_hook(self, hook: Optional["StepHookProtocol"]) -> None:
        if self._pending is not None and hook is not None:
            raise ValueError("Step hooks require synchronous actions and results.")
        self._on_step_hook = hook

    def _act(self, ready: Batch, random: bool) -> CollectActionBatchProtocol:
        if random:
            mapped = np.stack([self.action_space[i].sample() for i in ready.info.env_id])
            act = self.policy.map_action_inverse(mapped)
            policy = Batch()
            state = dist = None
        else:
            obs = cast(ObsBatchProtocol, Batch(obs=ready.obs, info=ready.info))
            result = self.policy(obs, ready.get("state"))
            act = to_numpy(result.act)
            if self.exploration_noise:
                act = self.policy.add_exploration_noise(act, obs)
            mapped = self.policy.map_action(act)
            policy = result.get("policy", Batch())
            state = result.get("state")
            if state is not None:
                policy.hidden_state = state
            dist = result.get("dist")
        TraceLogger.log(log, lambda: f"Action: {act}")
        return cast(
            CollectActionBatchProtocol,
            Batch(
                act=act, act_normalized=mapped, policy_entry=policy, dist=dist, hidden_state=state
            ),
        )

    def _step(self, ready: Batch, action: CollectActionBatchProtocol) -> Batch:
        ids = ready.info.env_id
        sent = Batch(obs=ready.obs, act=action.act, policy=action.policy_entry)
        if self._pending is not None:
            # A reply can belong to a different call to step() or even collect().
            _assign_rows(self._pending, ids, sent, self.env_num)
        obs, rew, terminated, truncated, info = self.env.step(action.act_normalized, ids)
        if self._pending is not None:
            sent = self._pending[info["env_id"]]
        elif not np.array_equal(ids, info["env_id"]):
            raise ValueError("Synchronous step must return the requested workers in order.")
        sent.update(
            obs_next=obs,
            rew=rew,
            terminated=terminated,
            truncated=truncated,
            done=np.logical_or(terminated, truncated),
            info=info,
            dist=action.dist if self._pending is None else None,
        )
        return sent

    def _reset_rows(self, ready: Batch, rows: np.ndarray, kwargs: dict[str, Any]) -> Batch:
        ids = ready.info.env_id[rows]
        obs, info = self.env.reset(env_id=ids, **kwargs)
        if not np.array_equal(ids, info["env_id"]):
            raise ValueError("Reset must return the requested workers in order.")
        initial = Batch(obs=obs, info=info)
        if len(rows) == len(ready):
            return initial
        _assign_rows(ready, rows, initial, len(ready))
        return ready

    def _run_episode_hook(
        self, start: int, last: int, length: int, env_id: int, allow_additions: bool
    ) -> None:
        assert self._on_episode_done_hook is not None
        # The start and exclusive end coincide when an episode fills a ring exactly.
        if start < 0:
            raise ValueError("The full episode is no longer available in replay.")
        edges = self.buffer.subbuffer_edges
        i = np.searchsorted(edges, start, side="right") - 1
        left, right = edges[i : i + 2]
        if length > right - left:
            raise ValueError("Episode hooks require the full episode to fit in replay.")
        indices = left + (start - left + np.arange(length)) % (right - left)
        episode = cast(EpisodeBatchProtocol, self.buffer[indices])
        if indices[-1] != last or not np.all(episode.info.env_id == env_id):
            raise ValueError("The full episode is no longer available in replay.")
        additions = self._on_episode_done_hook(episode)
        if not additions:
            return
        if not allow_additions:
            raise ValueError("Episode hook fields require synchronous n_episode collection.")
        for key, value in additions.items():
            if value.shape != (length,):
                raise ValueError(f"Expected one value per step for {key!r}, got {value.shape}.")

        # Keep derived fields out of replay's fixed transition schema.
        policy = self.buffer.policy
        if "episode" not in policy:
            policy.episode = Batch()
        new_columns = additions.keys() - policy.episode.get_keys()
        _assign_rows(policy.episode, indices, Batch(additions), self.buffer.maxsize)
        # Existing columns are shared views. Only new columns need to be bound.
        if new_columns and isinstance(self.buffer, ReplayBufferManager):
            self.buffer._set_batch_for_children()

    def _collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        random: bool = False,
        render: float | None = None,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> TCollectStats:
        if self._ready is None:
            raise ValueError("Call reset() or pass reset_before_collect=True before collecting.")
        reset_kwargs = gym_reset_kwargs or {}
        stats = self.collect_stats_class()
        steps = 0
        lengths: list[int] = []
        returns: list[float | np.ndarray] = []
        # Only a synchronous collector controls exactly which workers will reply.
        quota = n_episode if self._pending is None else None
        ready = self._ready if quota is None else self._ready[:quota]
        while True:
            action = self._act(ready, random)
            step = self._step(ready, action)
            if render:
                self.env.render()
                time.sleep(render)

            done = np.flatnonzero(step.done)
            ready = Batch(obs=step.obs_next, info=step.info)
            if "hidden_state" in step.policy:
                ready.state = step.policy.hidden_state
            if self._on_step_hook is not None:
                # Hooks may modify replay data, not the next policy inputs or worker routing.
                ready = ready[np.arange(len(ready))]
                self._on_step_hook(action, cast(RolloutBatchProtocol, step))
                if not (
                    np.array_equal(step.info.env_id, ready.info.env_id)
                    and np.array_equal(np.flatnonzero(step.done), done)
                    and np.array_equal(step.done, np.logical_or(step.terminated, step.truncated))
                ):
                    raise ValueError("Step hooks must not change worker IDs or episode boundaries.")
            stats.update_at_step_batch(cast(CollectStepBatchProtocol, step))
            step.pop("dist")
            indices, ep_returns, ep_lens, starts = self.buffer.add(
                cast(RolloutBatchProtocol, step), buffer_ids=ready.info.env_id
            )
            steps += len(indices)

            if done.size:
                lengths.extend(ep_lens[done])
                returns.extend(ep_returns[done])
                stats.update_at_episode_done(ep_lens[done], ep_returns[done])
                if self._on_episode_done_hook is not None:
                    for row in done:
                        self._run_episode_hook(
                            starts[row],
                            indices[row],
                            ep_lens[row],
                            ready.info.env_id[row],
                            allow_additions=quota is not None,
                        )
                # Retire only workers whose episodes just ended. Reset them together
                # after the last participating worker finishes.
                retire = max(0, len(ready) - (quota - len(lengths))) if quota is not None else 0
                if retire < len(done):
                    ready = self._reset_rows(ready, done[retire:], reset_kwargs)
                if n_episode is not None and len(lengths) >= n_episode:
                    break
                if retire:
                    ready = ready[np.delete(np.arange(len(ready)), done[:retire])]
            if n_step is not None and steps >= n_step:
                break

        if quota is None:
            self._ready = ready
        else:
            # Unselected workers may have been mid-episode when collection started.
            rows = np.arange(min(quota, self.env_num))
            original = self._ready
            if quota < self.env_num:
                # Don't write through the arrays returned to the caller by reset().
                original = original[np.arange(self.env_num)]
            self._ready = self._reset_rows(original, rows, reset_kwargs)
        stats.n_collected_steps = steps
        stats.n_collected_episodes = len(lengths)
        stats.lens = np.asarray(lengths, dtype=int)
        stats.returns = np.asarray(returns, dtype=float)
        return stats


class AsyncCollector(Collector[CollectStats]):
    """Match asynchronous replies to in-flight transitions by worker ID.

    All returned rows are stored, so a batch may exceed the requested budget.
    A batched action distribution cannot be paired with out-of-order replies.
    """

    def __init__(
        self,
        policy: Policy | Algorithm,
        env: BaseVectorEnv,
        buffer: ReplayBuffer | None = None,
        exploration_noise: bool = False,
        raise_on_nan_in_buffer: bool = ENABLE_VALIDATION,
    ) -> None:
        super().__init__(
            policy,
            env,
            buffer,
            exploration_noise=exploration_noise,
            raise_on_nan_in_buffer=raise_on_nan_in_buffer,
        )
        self._pending = Batch()


class StepHookProtocol(Protocol):
    """Inspect a synchronous step. Store additional columns in ``rollout_batch.policy``."""

    def __call__(
        self,
        action_batch: CollectActionBatchProtocol,
        rollout_batch: RolloutBatchProtocol,
    ) -> None:
        """The function to call when the hook is executed."""
        ...


class StepHook(StepHookProtocol, ABC):
    """Marker interface for step hooks.

    All step hooks in Tianshou will inherit from it, but only the corresponding protocol will be
    used in type hints. This makes it possible to discover all hooks in the codebase by looking up
    the hierarchy of this class (or the protocol itself) while still allowing the user to pass
    something like a lambda function as a hook.
    """

    @abstractmethod
    def __call__(
        self,
        action_batch: CollectActionBatchProtocol,
        rollout_batch: RolloutBatchProtocol,
    ) -> None: ...


class StepHookAddActionDistribution(StepHook):
    """Store per-row parameters under ``policy.action_dist``, not a batched distribution."""

    ACTION_DIST_KEY = "action_dist"

    def __call__(
        self,
        action_batch: CollectActionBatchProtocol,
        rollout_batch: RolloutBatchProtocol,
    ) -> None:
        dist = action_batch.dist
        if dist is None:
            return
        if isinstance(dist, Independent):
            dist = dist.base_dist
        if isinstance(dist, Categorical):
            params = Batch(probs=to_numpy(dist.probs))
        elif isinstance(dist, Normal):
            params = Batch(loc=to_numpy(dist.loc), scale=to_numpy(dist.scale))
        else:
            raise TypeError(f"Unsupported action distribution: {type(dist).__name__}")
        rollout_batch.policy[self.ACTION_DIST_KEY] = params


class EpisodeRolloutHookProtocol(Protocol):
    """A protocol for hooks (functions) that act on an entire collected episode.

    Can be used to add values to the buffer that are only known after the episode is finished.
    A prime example is something like the MC return to go.
    """

    def __call__(self, episode_batch: EpisodeBatchProtocol) -> dict[str, np.ndarray] | None:
        """Optionally return scalar columns for ``policy.episode``, one value per step.

        Adding fields requires synchronous episode collection. Reading an episode
        requires all of its transitions to still be present in replay.
        """
        ...


class EpisodeRolloutHook(EpisodeRolloutHookProtocol, ABC):
    """Marker interface for episode hooks.

    All episode hooks in Tianshou will inherit from it, but only the corresponding protocol will be
    used in type hints. This makes it possible to discover all hooks in the codebase by looking up
    the hierarchy of this class (or the protocol itself) while still allowing the user to pass
    something like a lambda function as a hook.
    """

    @abstractmethod
    def __call__(self, episode_batch: EpisodeBatchProtocol) -> dict[str, np.ndarray] | None: ...


class EpisodeRolloutHookMCReturn(EpisodeRolloutHook):
    """Adds the MC return to go as well as the full episode MC return to the transitions in the buffer.

    The latter will be constant for all transitions in the same episode and simply corresponds to
    the initial MC return to go. Useful for algorithms that rely on the monte carlo returns during training.
    """

    MC_RETURN_TO_GO_KEY = "mc_return_to_go"
    FULL_EPISODE_MC_RETURN_KEY = "full_episode_mc_return"

    class OutputDict(TypedDict):
        mc_return_to_go: np.ndarray
        full_episode_mc_return: np.ndarray

    def __init__(self, gamma: float = 0.99):
        if not 0 <= gamma <= 1:
            raise ValueError(f"Expected 0 <= gamma <= 1, but got {gamma=}.")
        self.gamma = gamma

    def __call__(  # type: ignore[override]
        self,
        episode_batch: RolloutBatchProtocol,
    ) -> "EpisodeRolloutHookMCReturn.OutputDict":
        mc_return_to_go = episode_mc_return_to_go(episode_batch.rew, self.gamma)
        full_episode_mc_return = np.full_like(mc_return_to_go, mc_return_to_go[0])

        return self.OutputDict(
            mc_return_to_go=mc_return_to_go,
            full_episode_mc_return=full_episode_mc_return,
        )


class EpisodeRolloutHookMerged(EpisodeRolloutHook):
    """Combines multiple episode hooks into a single one.

    If all hooks return `None`, this hook will also return `None`.
    """

    def __init__(
        self,
        *episode_rollout_hooks: EpisodeRolloutHookProtocol,
        check_overlapping_keys: bool = True,
    ):
        """
        :param episode_rollout_hooks: the hooks to combine
        :param check_overlapping_keys: whether to check for overlapping keys in the output of the hooks and
            raise a `KeyError` if any are found. Set to `False` to disable this check (can be useful
            if this becomes a performance bottleneck).
        """
        self.episode_rollout_hooks = episode_rollout_hooks
        self.check_overlapping_keys = check_overlapping_keys

    def __call__(self, episode_batch: EpisodeBatchProtocol) -> dict[str, np.ndarray] | None:
        result: dict[str, np.ndarray] = {}
        for rollout_hook in self.episode_rollout_hooks:
            new_entries = rollout_hook(episode_batch)
            if new_entries is None:
                continue

            if self.check_overlapping_keys and (
                duplicated_entries := set(new_entries).intersection(result)
            ):
                raise KeyError(
                    f"Combined rollout hook {rollout_hook} leads to previously "
                    f"computed entries that would be overwritten: {duplicated_entries=}. "
                    f"Consider combining hooks which will deliver non-overlapping entries to solve this.",
                )
            result.update(new_entries)
        if not result:
            return None
        return result
