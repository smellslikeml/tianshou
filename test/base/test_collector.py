from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, cast
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
import tqdm

import tianshou.data.collector as collector_module
from test.base.env import MoveToRightEnv, NXEnv
from tianshou.algorithm.algorithm_base import Policy, episode_mc_return_to_go
from tianshou.data import (
    AsyncCollector,
    Batch,
    CachedReplayBuffer,
    Collector,
    CollectStats,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    VectorReplayBuffer,
)
from tianshou.data.batch import BatchProtocol, TArr
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.data.collector import (
    EpisodeRolloutHookMCReturn,
    EpisodeRolloutHookMerged,
    StepHookAddActionDistribution,
    StepHookInput,
)
from tianshou.data.types import ObsBatchProtocol, RolloutBatchProtocol
from tianshou.env import BaseVectorEnv, DummyVectorEnv, SubprocVectorEnv, VectorEnvNormObs
from tianshou.trainer import OfflineTrainerParams, OffPolicyTrainer, OffPolicyTrainerParams


class MaxActionPolicy(Policy):
    def __init__(
        self,
        action_space: gym.spaces.Space | None = None,
        dict_state: bool = False,
        need_state: bool = True,
        action_shape: Sequence[int] | int | None = None,
    ) -> None:
        """Mock policy for testing, will always return an array of ones of the shape of the action space.
        Note that this doesn't make much sense for discrete action space (the output is then intepreted as
        logits, meaning all actions would be equally likely).

        :param action_space: the action space of the environment. If None, a dummy Box space will be used.
        :param bool dict_state: if the observation of the environment is a dict
        :param bool need_state: if the policy needs the hidden state (for RNN)
        """
        action_space = action_space or gym.spaces.Box(-1, 1, (1,))
        super().__init__(action_space=action_space)
        self.dict_state = dict_state
        self.need_state = need_state
        self.action_shape = action_shape

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Batch:
        if self.need_state:
            if state is None:
                state = np.zeros((len(batch.obs), 2))
            elif isinstance(state, np.ndarray | BatchProtocol):
                state += np.int_(1)
            elif isinstance(state, dict) and state.get("hidden") is not None:
                state["hidden"] += np.int_(1)
        if self.dict_state:
            if self.action_shape:
                action_shape = self.action_shape
            elif isinstance(batch.obs, Batch):
                action_shape = len(batch.obs["index"])
            else:
                action_shape = len(batch.obs)
            return Batch(act=np.ones(action_shape), state=state)
        action_shape = self.action_shape if self.action_shape else len(batch.obs)
        return Batch(act=np.ones(action_shape), state=state)


@pytest.fixture()
def collector_with_single_env() -> Collector[CollectStats]:
    """The env will be a MoveToRightEnv with size 5, sleep 0."""
    env = MoveToRightEnv(size=5, sleep=0)
    policy = MaxActionPolicy()
    collector = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    collector.reset()
    return collector


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
def test_collect_reset_preserves_complete_episodes(collector_cls: type[Collector]) -> None:
    collector = collector_cls(MaxActionPolicy(), DummyVectorEnv([lambda: MoveToRightEnv(3)]))
    for _ in range(2):
        collector.collect(n_episode=1, reset_before_collect=True)
    np.testing.assert_array_equal(np.asarray(collector.buffer[:].obs)[:, 0], [0, 1, 2, 0, 1, 2])

    collector.collect(n_step=2)
    with pytest.raises(ValueError, match="unfinished"):
        collector.collect(n_step=1, reset_before_collect=True)
    assert len(collector.buffer) == 8
    np.testing.assert_array_equal(collector.collect(n_step=1).lens, [3])
    collector.reset()
    assert len(collector.buffer) == 0


def test_reset_with_cache_only() -> None:
    buffer = CachedReplayBuffer(ReplayBuffer(0), 1, 4)
    collector = Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(3), buffer)
    collector.collect(n_step=1, reset_before_collect=True)
    with pytest.raises(ValueError, match="unfinished"):
        collector.reset_env()
    np.testing.assert_array_equal(collector.collect(n_episode=1).lens, [3])


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
def test_failed_step_requires_reset(collector_cls: type[Collector]) -> None:
    class Env(MoveToRightEnv):
        def step(self, action: int | np.ndarray) -> tuple:
            result = super().step(action)
            if self.steps == 1:
                raise RuntimeError("lost result")
            return result

    collector = collector_cls(MaxActionPolicy(), DummyVectorEnv([lambda: Env(3)]))
    with pytest.raises(RuntimeError, match="lost result"):
        collector.collect(n_step=1, reset_before_collect=True)
    with pytest.raises(ValueError, match="reset"):
        collector.collect(n_step=1)
    collector.collect(n_step=1, reset_before_collect=True)
    np.testing.assert_array_equal(np.asarray(collector.buffer[:].obs_next), [[1]])


def test_reset_after_on_policy_update() -> None:
    class Env(MoveToRightEnv):
        def _get_reward(self) -> int:
            return 1

    collector = Collector[CollectStats](MaxActionPolicy(), DummyVectorEnv([lambda: Env(3)] * 2))
    collector.reset()
    collector.collect(n_step=4)
    collector.reset_buffer(keep_statistics=True)

    # Only worker 0 completes its interrupted episode. Worker 1 has counters but no rows.
    first = collector.collect(n_episode=1)
    assert first.n_collected_steps == 1
    np.testing.assert_array_equal(first.lens, [3])
    np.testing.assert_array_equal(first.returns, [3])

    collector.reset_env()
    assert len(collector.buffer) == 1
    second = collector.collect(n_episode=2)
    np.testing.assert_array_equal(second.lens, [3, 3])
    np.testing.assert_array_equal(second.returns, [3, 3])


def test_trainer_resumes_only_live_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomStats(CollectStats):
        def update_at_episode_done(self, *args: Any, **kwargs: Any) -> None:
            pass

        def update_at_step_batch(self, *args: Any, **kwargs: Any) -> None:
            pass

    class Env(MoveToRightEnv):
        def step(self, action: int | np.ndarray) -> tuple:
            obs, rew, terminated, truncated, info = super().step(action)
            if terminated:
                info["event"] = "terminal"
            return obs, rew, terminated, truncated, info

    policy = MaxActionPolicy()
    env = Env(3)
    env.action_space = gym.spaces.Discrete(1, start=1)
    train = Collector(policy, env, collect_stats_class=CustomStats)
    train.collect(n_step=2, random=True, reset_before_collect=True)
    other = Collector[CollectStats](policy, MoveToRightEnv(3), train.buffer)
    with pytest.raises(ValueError, match="unfinished"):
        OffPolicyTrainer(Mock(), OffPolicyTrainerParams(training_collector=other)).reset()

    trainer = OffPolicyTrainer(
        Mock(),
        OffPolicyTrainerParams(training_collector=train, collection_step_num_env_steps=1),
    )
    trainer.reset()
    stats = trainer._collect_training_data()
    assert (stats.n_collected_steps, stats.n_collected_episodes) == (1, 1)
    np.testing.assert_array_equal(stats.lens, [3])
    np.testing.assert_array_equal(stats.returns, [1])
    assert train.buffer[:].info.event.tolist() == [None, None, "terminal"]
    monkeypatch.setattr(env, "_get_reward", lambda: np.nan)
    with pytest.raises(MalformedBufferError):
        trainer._collect_training_data()


def test_trainer_evaluates_consecutive_episodes() -> None:
    class Env(MoveToRightEnv):
        episode = 0

        def reset(self, *args: Any, **kwargs: Any) -> tuple:
            self.episode += 1
            return super().reset(*args, **kwargs)

        def _get_reward(self) -> int:
            return self.episode

    worker = Env(2)
    train_env = VectorEnvNormObs(DummyVectorEnv([lambda: MoveToRightEnv(3)]))
    test_env = VectorEnvNormObs(DummyVectorEnv([lambda: worker]), update_obs_rms=False)
    test_env.set_obs_rms(train_env.get_obs_rms())
    test = Collector[CollectStats](MaxActionPolicy(), test_env)
    test.collect(n_step=1, reset_before_collect=True)
    before_test: list[int] = []
    trainer = OffPolicyTrainer(
        Mock(),
        OffPolicyTrainerParams(
            training_collector=Collector(MaxActionPolicy(), train_env),
            test_collector=test,
            collection_step_num_env_steps=1,
            test_fn=lambda epoch, step: before_test.append(worker.episode),
        ),
    )
    trainer.reset()
    np.testing.assert_array_equal(test.buffer[:].rew, [2, 2])
    trainer._collect_training_data()
    trainer._collect_test_episodes()
    assert before_test == [1, 2]
    assert worker.episode == 3
    np.testing.assert_array_equal(test.buffer[:].rew, [3, 3])
    # The train reset and step shifted the mean from 0 to 0.5 between evaluations.
    np.testing.assert_allclose(np.asarray(test.buffer[:].obs)[0], [-1.0], atol=1e-5)


def test_training_and_evaluation_require_independent_resources() -> None:
    worker = MoveToRightEnv(3)
    train = Collector[CollectStats](
        MaxActionPolicy(), worker, on_episode_done_hook=EpisodeRolloutHookMCReturn()
    )
    same_buffer = Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(1), train.buffer)
    train.collect(n_episode=1, reset_before_collect=True)
    shared_envs: list[gym.Env | BaseVectorEnv] = [worker, train.env]
    for env in shared_envs:
        same_env = Collector[CollectStats](MaxActionPolicy(), env)
        with pytest.raises(ValueError, match="environments"):
            OffPolicyTrainerParams(training_collector=train, test_collector=same_env)
    with pytest.raises(ValueError, match="buffers"):
        OffPolicyTrainerParams(training_collector=train, test_collector=same_buffer)
    with pytest.raises(ValueError, match="offline"):
        OfflineTrainerParams(buffer=train.buffer, test_collector=same_buffer)
    np.testing.assert_allclose(train.buffer[:].policy.episode.mc_return_to_go, [0.99**2, 0.99, 1])


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
@pytest.mark.parametrize("tensor", [True, False])
def test_partial_reset_owns_only_next_inputs(collector_cls: type[Collector], tensor: bool) -> None:
    initial = torch.ones(1, 1)
    seen: list = []

    class Recurrent(MaxActionPolicy):
        def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
            if state is not None:
                seen.append(state.hidden.tolist())
            shape = (len(batch), 1)
            hidden = initial.expand(shape) if tensor else np.broadcast_to(initial.numpy(), shape)
            return Batch(act=np.ones(len(batch)), state=Batch(hidden=hidden))

    short = MoveToRightEnv(1)
    collector = collector_cls(
        Recurrent(), DummyVectorEnv([lambda: short, lambda: MoveToRightEnv(3)])
    )
    collector.collect(n_step=2, reset_before_collect=True)
    assert short.terminated  # No reset until the next action is requested.
    collector.collect(n_step=2)
    assert seen == [[[0.0], [1.0]]]
    assert initial.item() == 1.0
    data = collector.buffer[:]
    np.testing.assert_array_equal(np.asarray(data.obs_next)[:, 0], [1, 1, 1, 2])
    np.testing.assert_array_equal(data.policy.hidden_state.hidden, np.ones((4, 1)))


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
def test_reset_uses_the_next_requests_options(collector_cls: type[Collector]) -> None:
    worker = MoveToRightEnv(3)
    collector = collector_cls(MaxActionPolicy(), worker)
    collector.collect(n_episode=1, reset_before_collect=True)
    assert worker.terminated
    stats = collector.collect(n_step=1, gym_reset_kwargs={"options": {"state": 2}})
    np.testing.assert_array_equal(stats.lens, [1])
    np.testing.assert_array_equal(np.asarray(collector.buffer[:].obs)[:, 0], [0, 1, 2, 2])


@pytest.mark.parametrize("ids", [[0], [0, 0], [1, 2]])
def test_first_reset_requires_each_worker_once(
    ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    env = DummyVectorEnv([lambda: MoveToRightEnv(3)] * 2)
    monkeypatch.setattr(env, "reset", lambda: (np.zeros((len(ids), 1)), {"env_id": np.array(ids)}))
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    with pytest.raises(ValueError, match="one row per environment"):
        collector.reset()
    assert not collector.is_initialized


def test_collector() -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [2, 3, 4, 5]]

    subproc_venv_4_envs = SubprocVectorEnv(env_fns)
    dummy_venv_4_envs = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()
    single_env = env_fns[0]()
    c_single_env = Collector[CollectStats](
        policy,
        single_env,
        ReplayBuffer(size=100),
    )
    c_single_env.reset()
    c_single_env.collect(n_step=3)
    assert len(c_single_env.buffer) == 3
    # TODO: direct attr access is an arcane way of using the buffer, it should be never done
    #  The placeholders for entries are all zeros, so buffer.obs is an array filled with 3
    #  observations, and 97 zeros.
    #  However, buffer[:] will have all attributes with length three... The non-filled entries are removed there

    # See above. For the single env, we start with obs=0, obs_next=1.
    # We move to obs=1, obs_next=2,
    # then the env is reset and we move to obs=0
    # Making one more step results in obs_next=1
    # The final 0 in the buffer.obs is because the buffer is initialized with zeros and the direct attr access
    assert np.allclose(c_single_env.buffer.obs[:4, 0], [0, 1, 0, 0])
    obs_next = c_single_env.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1])
    keys = np.zeros(100)
    keys[:3] = 1
    assert np.allclose(c_single_env.buffer.info["key"], keys)
    for e in c_single_env.buffer.info["env"][:3]:
        assert isinstance(e, MoveToRightEnv)
    assert np.allclose(c_single_env.buffer.info["env_id"], 0)
    rews = np.zeros(100)
    rews[:3] = [0, 1, 0]
    assert np.allclose(c_single_env.buffer.rew, rews)
    # At this point, the buffer contains obs 0 -> 1 -> 0

    # Finish the partial episode and collect two more, without resetting in between.
    c_single_env.collect(n_episode=3)
    assert len(c_single_env.buffer) == 8
    assert np.allclose(c_single_env.buffer.obs[:10, 0], [0, 1, 0, 1, 0, 1, 0, 1, 0, 0])
    obs_next = c_single_env.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1, 2, 1, 2, 1, 2])
    assert np.allclose(c_single_env.buffer.info["key"][:8], 1)
    for e in c_single_env.buffer.info["env"][:8]:
        assert isinstance(e, MoveToRightEnv)
    assert np.allclose(c_single_env.buffer.info["env_id"][:8], 0)
    assert np.allclose(c_single_env.buffer.rew[:8], [0, 1, 0, 1, 0, 1, 0, 1])
    c_single_env.collect(n_step=3, random=True)

    c_subproc_venv_4_envs = Collector[CollectStats](
        policy,
        subproc_venv_4_envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_subproc_venv_4_envs.reset()

    # Collect some steps
    c_subproc_venv_4_envs.collect(n_step=8)
    obs = np.zeros(100)
    valid_indices = [0, 1, 25, 26, 50, 51, 75, 76]
    obs[valid_indices] = [0, 1, 0, 1, 0, 1, 0, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.obs[:, 0], obs)
    obs_next = c_subproc_venv_4_envs.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1, 2, 1, 2, 1, 2])
    keys = np.zeros(100)
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["key"], keys)
    for e in c_subproc_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids = np.zeros(100)
    env_ids[valid_indices] = [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["env_id"], env_ids)
    rews = np.zeros(100)
    rews[valid_indices] = [0, 1, 0, 0, 0, 0, 0, 0]
    assert np.allclose(c_subproc_venv_4_envs.buffer.rew, rews)

    # we previously collected 8 steps, 2 from each env, now we collect 4 episodes
    # each env will contribute an episode, which will be of lens 2 (first env was reset), 1, 2, 3
    # So we get 8 + 2+1+2+3 = 16 steps
    c_subproc_venv_4_envs.collect(n_episode=4)
    assert len(c_subproc_venv_4_envs.buffer) == 16

    valid_indices = [2, 3, 27, 52, 53, 77, 78, 79]
    obs[valid_indices] = [0, 1, 2, 2, 3, 2, 3, 4]
    assert np.allclose(c_subproc_venv_4_envs.buffer.obs[:, 0], obs)
    obs_next = c_subproc_venv_4_envs.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(
        obs_next,
        [1, 2, 1, 2, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5],
    )
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["key"], keys)
    for e in c_subproc_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids[valid_indices] = [0, 0, 1, 2, 2, 3, 3, 3]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["env_id"], env_ids)
    rews[valid_indices] = [0, 1, 1, 0, 1, 0, 0, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.rew, rews)
    c_subproc_venv_4_envs.collect(n_episode=4, random=True)

    c_dummy_venv_4_envs = Collector[CollectStats](
        policy,
        dummy_venv_4_envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_dummy_venv_4_envs.reset()
    c_dummy_venv_4_envs.collect(n_episode=7)
    obs1 = obs.copy()
    obs1[[4, 5, 28, 29, 30]] = [0, 1, 0, 1, 2]
    obs2 = obs.copy()
    obs2[[28, 29, 30, 54, 55, 56, 57]] = [0, 1, 2, 0, 1, 2, 3]
    c2obs = c_dummy_venv_4_envs.buffer.obs[:, 0]
    assert np.all(c2obs == obs1) or np.all(c2obs == obs2)
    c_dummy_venv_4_envs.reset_env()
    c_dummy_venv_4_envs.reset_buffer()
    assert c_dummy_venv_4_envs.collect(n_episode=8).n_collected_episodes == 8
    valid_indices = [4, 5, 28, 29, 30, 54, 55, 56, 57]
    obs[valid_indices] = [0, 1, 0, 1, 2, 0, 1, 2, 3]
    assert np.all(c_dummy_venv_4_envs.buffer.obs[:, 0] == obs)
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_dummy_venv_4_envs.buffer.info["key"], keys)
    for e in c_dummy_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids[valid_indices] = [0, 0, 1, 1, 1, 2, 2, 2, 2]
    assert np.allclose(c_dummy_venv_4_envs.buffer.info["env_id"], env_ids)
    rews[valid_indices] = [0, 1, 0, 0, 1, 0, 0, 0, 1]
    assert np.allclose(c_dummy_venv_4_envs.buffer.rew, rews)
    c_dummy_venv_4_envs.collect(n_episode=4, random=True)

    # test corner case
    with pytest.raises(ValueError):
        Collector[CollectStats](policy, dummy_venv_4_envs, ReplayBuffer(10))
    with pytest.raises(ValueError):
        Collector[CollectStats](policy, dummy_venv_4_envs, PrioritizedReplayBuffer(10, 0.5, 0.5))
    with pytest.raises(ValueError):
        c_dummy_venv_4_envs.collect()

    def get_env_factory(i: int, t: str) -> Callable[[], NXEnv]:
        return lambda: NXEnv(i, t)

    # test NXEnv
    for obs_type in ["array", "object"]:
        envs = SubprocVectorEnv([get_env_factory(i=i, t=obs_type) for i in [5, 10, 15, 20]])
        c_suproc_new = Collector[CollectStats](
            policy,
            envs,
            VectorReplayBuffer(total_size=100, buffer_num=4),
        )
        c_suproc_new.reset()
        c_suproc_new.collect(n_step=6)
        assert c_suproc_new.buffer.obs.dtype == object


@pytest.fixture()
def async_collector_and_env_lens() -> tuple[AsyncCollector, list[int]]:
    env_lens = [2, 3, 4, 5]
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0.001, random_sleep=True) for i in env_lens]

    venv = SubprocVectorEnv(env_fns, wait_num=len(env_fns) - 1)
    policy = MaxActionPolicy()
    bufsize = 60
    async_collector = AsyncCollector(
        policy,
        venv,
        VectorReplayBuffer(total_size=bufsize * 4, buffer_num=4),
    )
    async_collector.reset()
    return async_collector, env_lens


class TestAsyncCollector:
    def test_collect_without_argument_gives_error(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        with pytest.raises(ValueError):
            c1.collect()

    def test_collect_one_episode_async(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        result = c1.collect(n_episode=1)
        assert result.n_collected_episodes >= 1

    def test_enough_episodes_two_collection_cycles_n_episode_without_reset(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        n_episode = 2
        result_c1 = c1.collect(n_episode=n_episode, reset_before_collect=False)
        assert result_c1.n_collected_episodes >= n_episode
        result_c2 = c1.collect(n_episode=n_episode, reset_before_collect=False)
        assert result_c2.n_collected_episodes >= n_episode

    def test_enough_episodes_two_collection_cycles_n_episode_with_reset(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        n_episode = 2
        result_c1 = c1.collect(n_episode=n_episode, reset_before_collect=True)
        assert result_c1.n_collected_episodes >= n_episode
        # An async batch can leave other workers mid-episode. Explicitly discard it.
        c1.reset()
        result_c2 = c1.collect(n_episode=n_episode)
        assert result_c2.n_collected_episodes >= n_episode

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_n_episode(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        ptr = [0, 0, 0, 0]
        bufsize = 60
        for n_episode in tqdm.trange(1, 30, desc="test async n_episode"):
            result = c1.collect(n_episode=n_episode)
            assert result.n_collected_episodes >= n_episode
            # check buffer data, obs and obs_next, env_id
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_n_step(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        bufsize = 60
        ptr = [0, 0, 0, 0]
        for n_step in tqdm.trange(1, 15, desc="test async n_step"):
            result = c1.collect(n_step=n_step)
            assert result.n_collected_steps >= n_step
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_first_n_episode_then_n_step(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        bufsize = 60
        ptr = [0, 0, 0, 0]
        for n_episode in tqdm.trange(1, 30, desc="test async n_episode"):
            result = c1.collect(n_episode=n_episode)
            assert result.n_collected_episodes >= n_episode
            # check buffer data, obs and obs_next, env_id
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)
        # test async n_step, for now the buffer should be full of data, thus no bincount stuff as above
        for n_step in tqdm.trange(1, 15, desc="test async n_step"):
            result = c1.collect(n_step=n_step)
            assert result.n_collected_steps >= n_step
            for i in range(4):
                env_len = i + 2
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id == i)
                assert np.all(buf.obs.reshape(-1, env_len) == seq)
                assert np.all(buf.obs_next.reshape(-1, env_len) == seq + 1)


def test_collector_with_dict_state() -> None:
    env = MoveToRightEnv(size=5, sleep=0, dict_state=True)
    policy = MaxActionPolicy(dict_state=True)
    c0 = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    c0.reset()
    c0.collect(n_step=3)
    c0.collect(n_episode=2)
    assert len(c0.buffer) == 10  # 3 + two episodes with 5 steps each
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, dict_state=True) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    envs.seed(666)
    obs, info = envs.reset()
    assert not np.isclose(obs[0]["rand"], obs[1]["rand"])
    c1 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c1.reset()
    c1.collect(n_step=12)
    result = c1.collect(n_episode=8)
    assert result.n_collected_episodes == 8
    lens = np.bincount(result.lens)
    assert (result.n_collected_steps == 21 and np.all(lens == [0, 0, 2, 2, 2, 2])) or (
        result.n_collected_steps == 20 and np.all(lens == [0, 0, 3, 1, 2, 2])
    )
    batch, _ = c1.buffer.sample(10)
    c0.buffer.update(c1.buffer)
    assert len(c0.buffer) in [42, 43]
    cur_obs = c0.buffer[:].obs
    assert isinstance(cur_obs, Batch)
    if len(c0.buffer) == 42:
        assert np.all(
            cur_obs.index[..., 0]
            == [
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
            ],
        ), cur_obs.index[..., 0]
    else:
        assert np.all(
            cur_obs.index[..., 0]
            == [
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
            ],
        ), cur_obs.index[..., 0]
    c2 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4, stack_num=4),
    )
    c2.reset()
    c2.collect(n_episode=10)
    batch, _ = c2.buffer.sample(10)


def test_collector_with_multi_agent() -> None:
    multi_agent_env = MoveToRightEnv(size=5, sleep=0, ma_rew=4)
    policy = MaxActionPolicy()
    c_single_env = Collector[CollectStats](policy, multi_agent_env, ReplayBuffer(size=100))
    c_single_env.reset()
    multi_env_returns = c_single_env.collect(n_step=3).returns
    # c_single_env has length 3
    # We have no full episodes, so no returns yet
    assert len(multi_env_returns) == 0

    single_env_returns = c_single_env.collect(n_episode=2).returns
    # now two episodes. Since we have 4 a agents, the returns have shape (2, 4)
    assert single_env_returns.shape == (2, 4)
    assert np.all(single_env_returns == 1)

    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, ma_rew=4) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    c_multi_env_ma = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_multi_env_ma.reset()
    multi_env_returns = c_multi_env_ma.collect(n_step=12).returns
    # each env makes 3 steps, the first two envs are done and result in two finished episodes
    assert multi_env_returns.shape == (2, 4) and np.all(multi_env_returns == 1), multi_env_returns
    multi_env_returns = c_multi_env_ma.collect(n_episode=8).returns
    assert multi_env_returns.shape == (8, 4)
    assert np.all(multi_env_returns == 1)
    batch, _ = c_multi_env_ma.buffer.sample(10)
    print(batch)
    c_single_env.buffer.update(c_multi_env_ma.buffer)
    assert len(c_single_env.buffer) in [42, 43]
    if len(c_single_env.buffer) == 42:
        multi_env_returns = np.array(
            [
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
            ],
        )
    else:
        multi_env_returns = np.array(
            [
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
            ],
        )
    assert np.all(c_single_env.buffer[:].rew == [[x] * 4 for x in multi_env_returns])
    assert np.all(c_single_env.buffer[:].done == multi_env_returns)
    c2 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4, stack_num=4),
    )
    c2.reset()
    multi_env_returns = c2.collect(n_episode=10).returns
    assert multi_env_returns.shape == (10, 4)
    assert np.all(multi_env_returns == 1)
    batch, _ = c2.buffer.sample(10)


def test_collector_with_atari_setting() -> None:
    reference_obs = np.zeros([6, 4, 84, 84])
    for i in range(6):
        reference_obs[i, 3, np.arange(84), np.arange(84)] = i
        reference_obs[i, 2, np.arange(84)] = i
        reference_obs[i, 1, :, np.arange(84)] = i
        reference_obs[i, 0] = i

    # atari single buffer
    env = MoveToRightEnv(size=5, sleep=0, array_state=True)
    policy = MaxActionPolicy()
    c0 = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    c0.reset()
    c0.collect(n_step=6)
    c0.collect(n_episode=2)
    assert c0.buffer.obs.shape == (100, 4, 84, 84)
    assert c0.buffer.obs_next.shape == (100, 4, 84, 84)
    assert len(c0.buffer) == 15  # 6 + 2 episodes with 5 steps each
    obs = np.zeros_like(c0.buffer.obs)
    obs[np.arange(15)] = reference_obs[np.arange(15) % 5]
    assert np.all(obs == c0.buffer.obs)

    c1 = Collector[CollectStats](policy, env, ReplayBuffer(size=100, ignore_obs_next=True))
    c1.collect(n_episode=3, reset_before_collect=True)
    assert np.allclose(c0.buffer.obs, c1.buffer.obs)
    with pytest.raises(AttributeError):
        c1.buffer.obs_next  # noqa: B018
    assert np.all(reference_obs[[1, 2, 3, 4, 4] * 3] == c1.buffer[:].obs_next)

    c2 = Collector[CollectStats](
        policy,
        env,
        ReplayBuffer(size=100, ignore_obs_next=True, save_only_last_obs=True),
    )
    c2.reset()
    c2.collect(n_step=8)
    assert c2.buffer.obs.shape == (100, 84, 84)
    obs = np.zeros_like(c2.buffer.obs)
    obs[np.arange(8)] = reference_obs[[0, 1, 2, 3, 4, 0, 1, 2], -1]
    assert np.all(c2.buffer.obs == obs)
    obs_next = c2.buffer[:].obs_next
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, reference_obs[[1, 2, 3, 4, 4, 1, 2, 2], -1])

    # atari multi buffer
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, array_state=True) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    c3 = Collector[CollectStats](policy, envs, VectorReplayBuffer(total_size=100, buffer_num=4))
    c3.reset()
    c3.collect(n_step=12)
    result_cached_buffer_collect_9_episodes = c3.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert c3.buffer.obs.shape == (100, 4, 84, 84)
    obs = np.zeros_like(c3.buffer.obs)
    obs[np.arange(8)] = reference_obs[[0, 1, 0, 1, 0, 1, 0, 1]]
    obs[np.arange(25, 34)] = reference_obs[[0, 1, 2, 0, 1, 2, 0, 1, 2]]
    obs[np.arange(50, 58)] = reference_obs[[0, 1, 2, 3, 0, 1, 2, 3]]
    obs[np.arange(75, 85)] = reference_obs[[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert np.all(obs == c3.buffer.obs)
    obs_next = np.zeros_like(c3.buffer.obs_next)
    obs_next[np.arange(8)] = reference_obs[[1, 2, 1, 2, 1, 2, 1, 2]]
    obs_next[np.arange(25, 34)] = reference_obs[[1, 2, 3, 1, 2, 3, 1, 2, 3]]
    obs_next[np.arange(50, 58)] = reference_obs[[1, 2, 3, 4, 1, 2, 3, 4]]
    obs_next[np.arange(75, 85)] = reference_obs[[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]]
    assert np.all(obs_next == c3.buffer.obs_next)
    c4 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(
            total_size=100,
            buffer_num=4,
            stack_num=4,
            ignore_obs_next=True,
            save_only_last_obs=True,
        ),
    )
    c4.reset()
    c4.collect(n_step=12)
    result_cached_buffer_collect_9_episodes = c4.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert c4.buffer.obs.shape == (100, 84, 84)
    obs = np.zeros_like(c4.buffer.obs)
    slice_obs = reference_obs[:, -1]
    obs[np.arange(8)] = slice_obs[[0, 1, 0, 1, 0, 1, 0, 1]]
    obs[np.arange(25, 34)] = slice_obs[[0, 1, 2, 0, 1, 2, 0, 1, 2]]
    obs[np.arange(50, 58)] = slice_obs[[0, 1, 2, 3, 0, 1, 2, 3]]
    obs[np.arange(75, 85)] = slice_obs[[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert np.all(c4.buffer.obs == obs)
    obs_next = np.zeros([len(c4.buffer), 4, 84, 84])
    ref_index = np.array(
        [
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            2,
            1,
            2,
            2,
            1,
            2,
            2,
            1,
            2,
            3,
            3,
            1,
            2,
            3,
            3,
            1,
            2,
            3,
            4,
            4,
            1,
            2,
            3,
            4,
            4,
        ],
    )
    obs_next[:, -1] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -2] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -3] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -4] = slice_obs[ref_index]
    assert np.all(obs_next == c4.buffer[:].obs_next)

    buf = ReplayBuffer(100, stack_num=4, ignore_obs_next=True, save_only_last_obs=True)
    collector_cached_buffer = Collector[CollectStats](policy, envs, CachedReplayBuffer(buf, 4, 10))
    collector_cached_buffer.reset()
    result_cached_buffer_collect_12_steps = collector_cached_buffer.collect(n_step=12)
    assert len(buf) == 5
    assert len(collector_cached_buffer.buffer) == 12
    result_cached_buffer_collect_9_episodes = collector_cached_buffer.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert len(buf) == 35
    assert np.all(
        buf.obs[: len(buf)]
        == slice_obs[
            [
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                4,
            ]
        ],
    )
    assert np.all(
        buf[:].obs_next[:, -1]
        == slice_obs[
            [
                1,
                1,
                1,
                2,
                2,
                1,
                1,
                1,
                2,
                3,
                3,
                1,
                2,
                3,
                4,
                4,
                1,
                1,
                1,
                2,
                2,
                1,
                1,
                1,
                2,
                3,
                3,
                1,
                2,
                2,
                1,
                2,
                3,
                4,
                4,
            ]
        ],
    )
    assert len(buf) == len(collector_cached_buffer.buffer)

    # test buffer=None
    collector_default_buffer = Collector[CollectStats](policy, envs)
    collector_default_buffer.reset()
    result_default_buffer_collect_12_steps = collector_default_buffer.collect(n_step=12)
    for key in ["n_collected_episodes", "n_collected_steps", "returns", "lens"]:
        assert np.allclose(
            getattr(result_default_buffer_collect_12_steps, key),
            getattr(result_cached_buffer_collect_12_steps, key),
        )
    result2 = collector_default_buffer.collect(n_episode=9)
    for key in ["n_collected_episodes", "n_collected_steps", "returns", "lens"]:
        assert np.allclose(
            getattr(result2, key),
            getattr(result_cached_buffer_collect_9_episodes, key),
        )


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
def test_collector_envpool_gym_reset_return_info(collector_cls: type[Collector]) -> None:
    envpool = pytest.importorskip("envpool")
    envs = envpool.make_gymnasium(
        "Pendulum-v1", num_envs=4, gym_reset_return_info=True, max_episode_steps=2
    )
    policy = MaxActionPolicy(action_shape=(len(envs), 1))
    collector = collector_cls(policy, envs, exploration_noise=True)
    try:
        collector.reset()
        stats = collector.collect(n_step=12)
        np.testing.assert_array_equal(stats.lens, [2] * 4)
        data = collector.buffer[:]
        np.testing.assert_array_equal(data.info.env_id, np.repeat(np.arange(4), 3))
        np.testing.assert_array_equal(data.truncated, np.tile([False, True, False], 4))
    finally:
        collector.close()


@pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
def test_completed_workers_keep_their_own_data(
    monkeypatch: pytest.MonkeyPatch, collector_cls: type[Collector]
) -> None:
    class Worker(gym.Env):
        action_space = gym.spaces.Discrete(32)
        observation_space = gym.spaces.MultiDiscrete([3, 4])

        def __init__(self, i: int) -> None:
            self.i = i
            self.t = i + 1

        def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
            assert self.t == self.i + 1  # No duplicate resets or interrupting idle workers.
            self.t = 0
            return np.array([self.i, 0]), {"start": True}

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
            assert action == 10 * self.i + self.t
            self.t += 1
            done = self.t == self.i + 1
            info = {"end": {"score": self.t, "name": "end"}} if done else {}
            return np.array([self.i, self.t]), float(action), done, False, info

    class CheckInput(MaxActionPolicy):
        def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
            ids, t = np.asarray(batch.obs).T
            np.testing.assert_array_equal(batch.info.env_id, ids)
            np.testing.assert_array_equal(batch.info.get("start", np.zeros_like(t)), t == 0)
            np.testing.assert_array_equal(np.zeros_like(t) if state is None else state, t)
            if "end" in batch.info:
                assert not batch.info.end.score.any()
            return Batch(act=10 * ids + t + 0.25, state=t + 1)

        def map_action(self, act: TArr) -> np.ndarray:
            return np.asarray(act, dtype=int)

    asynchronous = collector_cls is AsyncCollector
    env = DummyVectorEnv([partial(Worker, i) for i in range(3)], wait_num=2 if asynchronous else 3)
    if asynchronous:
        # Reverse the first two completions, leaving one in flight across calls.
        monkeypatch.setattr(env.worker_class, "wait", lambda workers, n, timeout: workers[:n][::-1])
    collector = collector_cls(CheckInput(env.action_space[0]), env, VectorReplayBuffer(12, 3))
    collector.reset()
    collector.collect(n_step=6)
    if not asynchronous:
        collector.collect(n_episode=2)
    collector.collect(n_step=9)
    data = collector.buffer[:]
    ids, t = np.asarray(data.obs).T
    np.testing.assert_array_equal(data.info.env_id, ids)
    np.testing.assert_array_equal(data.act, 10 * ids + t + 0.25)
    np.testing.assert_array_equal(np.asarray(data.obs_next)[:, 1], t + 1)
    np.testing.assert_array_equal(data.info.end.score, np.where(data.done, t + 1, 0))
    assert data.info.end.name.tolist() == ["end" if done else None for done in data.done]
    assert "start" not in data.info


def test_collector_with_vector_env() -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 8, 9, 10]]

    dum = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()

    c2 = Collector[CollectStats](
        policy,
        dum,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )

    c2.reset()

    c1r = c2.collect(n_episode=2)
    assert np.array_equal(np.array([1, 8]), c1r.lens)
    c2r = c2.collect(n_episode=10)
    assert np.array_equal(np.array([1, 1, 1, 1, 1, 1, 1, 8, 9, 10]), c2r.lens)
    c3r = c2.collect(n_step=20)
    assert np.array_equal(np.array([1, 1, 1, 1, 1]), c3r.lens)
    c4r = c2.collect(n_step=20)
    assert np.array_equal(np.array([1, 1, 1, 8, 1, 9, 1, 10]), c4r.lens)


def test_async_collector_with_vector_env() -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 8, 9, 10]]

    dum = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()
    c1 = AsyncCollector(
        policy,
        dum,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )

    c1r = c1.collect(n_episode=10, reset_before_collect=True)
    assert np.array_equal(np.array([1, 1, 1, 1, 1, 1, 1, 1, 8, 1, 9]), c1r.lens)
    c2r = c1.collect(n_step=20)
    assert np.array_equal(np.array([1, 10, 1, 1, 1, 1]), c2r.lens)


def test_action_distribution_stats_follow_collected_steps() -> None:
    scales = torch.empty(2)

    class PolicyWithDist(MaxActionPolicy):
        def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
            ids = torch.as_tensor(batch.info.env_id)
            scale = scales[: len(ids)].copy_(ids + 1.0)
            return Batch(act=np.ones(len(ids)), dist=torch.distributions.Normal(0.0, scale))

    env = DummyVectorEnv([lambda: MoveToRightEnv(2), lambda: MoveToRightEnv(3)])
    collector = Collector[CollectStats](
        PolicyWithDist(), env, VectorReplayBuffer(12, 2, stack_num=2)
    )
    stats = collector.collect(n_episode=2, reset_before_collect=True)
    assert stats.n_collected_steps == 5
    assert stats.pred_dist_std_array is not None
    np.testing.assert_array_equal(stats.pred_dist_std_array, [[1], [2], [1], [2], [2]])
    assert stats.pred_dist_std_array_stat is not None
    assert stats.pred_dist_std_array_stat[0].mean == pytest.approx(1.6)


class TestCollectStatsAndHooks:
    @staticmethod
    def test_action_distribution_is_stored_per_worker() -> None:
        probs = torch.tensor([[0.8, 0.2], [0.35, 0.65]])
        dist: torch.distributions.Distribution = torch.distributions.Categorical(probs=probs)

        class PolicyWithDist(MaxActionPolicy):
            def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
                return Batch(act=np.ones(2), dist=dist)

        collector = Collector[CollectStats](
            PolicyWithDist(),
            DummyVectorEnv([lambda: MoveToRightEnv(3)] * 2),
            on_step_hook=StepHookAddActionDistribution(),
            raise_on_nan_in_buffer=True,
        )
        with pytest.raises(ValueError, match="random"):
            collector.collect(n_step=2, random=True, reset_before_collect=True)
        assert not collector.is_initialized
        collector.collect(n_step=2, reset_before_collect=True)
        with pytest.raises(ValueError, match="random"):
            collector.collect(n_step=2, random=True)
        dist = torch.distributions.Normal(torch.zeros(2), torch.ones(2))
        with pytest.raises(ValueError, match="same fields"):
            collector.collect(n_step=2)
        np.testing.assert_allclose(collector.buffer[:].policy.step.probs, probs.numpy())

    @staticmethod
    def test_recording_requires_a_distribution() -> None:
        env = MoveToRightEnv(3)
        collector = Collector[CollectStats](
            MaxActionPolicy(), env, on_step_hook=StepHookAddActionDistribution()
        )
        with pytest.raises(ValueError, match="distribution"):
            collector.collect(n_step=1, reset_before_collect=True)
        assert env.steps == len(collector.buffer) == 0

    @staticmethod
    def test_episode_hook_requires_complete_collection() -> None:
        env = DummyVectorEnv([lambda: MoveToRightEnv(3)] * 2)
        collector = Collector[CollectStats](
            MaxActionPolicy(), env, on_episode_done_hook=EpisodeRolloutHookMCReturn()
        )
        collector.reset()
        with pytest.raises(ValueError, match="n_episode"):
            collector.collect(n_step=4)
        assert collector.is_initialized
        assert len(collector.buffer) == 0
        collector.collect(n_episode=2)
        expected = [0.99**2, 0.99, 1.0] * 2
        np.testing.assert_allclose(collector.buffer[:].policy.episode.mc_return_to_go, expected)
        collector.reset_buffer()
        with pytest.raises(ValueError, match="replay"):
            Collector(MaxActionPolicy(), env, collector.buffer)

    @staticmethod
    @pytest.mark.parametrize("hook_first", [True, False])
    def test_hook_rejects_sharing_replay_before_stepping(hook_first: bool) -> None:
        buffer = VectorReplayBuffer(10, 1)
        writer = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(2),
            buffer,
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        plain = Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(2), buffer)
        first, second = (writer, plain) if hook_first else (plain, writer)
        first.collect(n_episode=1, reset_before_collect=True)
        with pytest.raises(ValueError, match="replay"):
            second.collect(n_episode=1, reset_before_collect=True)
        assert not second.is_initialized
        assert len(buffer) == 2
        if hook_first:
            np.testing.assert_allclose(buffer[:].policy.episode.mc_return_to_go, [0.99, 1])

    @staticmethod
    def test_hook_setup_rejects_unsupported_replay_and_async() -> None:
        env = DummyVectorEnv([lambda: MoveToRightEnv(2)])
        policy = MaxActionPolicy()
        with pytest.raises(ValueError, match="stack_num"):
            Collector(policy, env, ReplayBuffer(10, stack_num=2), on_step_hook=lambda _: None)
        with pytest.raises(ValueError, match="synchronous"):
            AsyncCollector(policy, env, on_step_hook=lambda _: None)
        with pytest.raises(ValueError, match="non-cached"):
            Collector(
                policy,
                env,
                CachedReplayBuffer(ReplayBuffer(3), 1, 2),
                on_episode_done_hook=EpisodeRolloutHookMCReturn(),
            )

    @staticmethod
    def test_failed_step_hook_does_not_resume_stale_inputs() -> None:
        hook = Mock(side_effect=[RuntimeError("bad step"), None])
        train = Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(3), on_step_hook=hook)
        with pytest.raises(RuntimeError, match="bad step"):
            train.collect(n_step=1, reset_before_collect=True)
        assert not train.is_initialized
        OffPolicyTrainer(Mock(), OffPolicyTrainerParams(training_collector=train)).reset()
        train.collect(n_step=1)
        np.testing.assert_array_equal(np.asarray(train.buffer[:].obs_next), [[1]])

    @staticmethod
    @pytest.mark.parametrize("record", [True, False])
    def test_failed_reset_preserves_completed_hook_data(record: bool) -> None:
        class FailsOnce(MoveToRightEnv):
            resets = 0

            def reset(self, *args: Any, **kwargs: Any) -> tuple:
                self.resets += 1
                if self.resets == 2:
                    raise RuntimeError("reset failed")
                return super().reset(*args, **kwargs)

        collector = Collector[CollectStats](
            MaxActionPolicy(),
            FailsOnce(2),
            on_episode_done_hook=EpisodeRolloutHookMCReturn() if record else lambda _: None,
        )
        collector.collect(n_episode=1, reset_before_collect=True)
        with pytest.raises(RuntimeError, match="reset failed"):
            collector.collect(n_episode=1)
        assert not collector.is_initialized
        OffPolicyTrainer(Mock(), OffPolicyTrainerParams(training_collector=collector)).reset()
        assert len(collector.buffer) == 2
        collector.collect(n_episode=1)
        assert len(collector.buffer) == 4
        if record:
            np.testing.assert_allclose(
                collector.buffer[:].policy.episode.mc_return_to_go, [0.99, 1] * 2
            )

    @staticmethod
    def test_episode_hook_full_lap_and_late_info() -> None:
        class LateInfo(MoveToRightEnv):
            def step(self, action: np.ndarray | int) -> tuple:
                obs, rew, terminated, truncated, info = super().step(action)
                if self.size == 3:
                    info["late"] = True
                return obs, rew, terminated, truncated, info

        env = LateInfo(1)
        buffer = VectorReplayBuffer(3, 1)
        collector = Collector[CollectStats](
            MaxActionPolicy(need_state=False),
            env,
            buffer,
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        collector.collect(n_episode=1, reset_before_collect=True)
        np.testing.assert_array_equal(buffer.buffers[0][:].policy.episode.mc_return_to_go, [1.0])

        env.size = 3
        collector.collect(n_episode=1)
        episode = buffer[:]
        np.testing.assert_array_equal(episode.info.late, True)
        np.testing.assert_allclose(episode.policy.episode.mc_return_to_go, [0.99**2, 0.99, 1.0])

    @staticmethod
    def test_episode_hook_checks_lengths_before_writing() -> None:
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(2),
            on_episode_done_hook=Mock(
                side_effect=[
                    {"valid": np.ones(2), "short": np.array([1.0])},
                    {"valid": np.ones(2)},
                ]
            ),
        )
        with pytest.raises(ValueError, match="short"):
            collector.collect(n_episode=1, reset_before_collect=True)
        assert "episode" not in collector.buffer[:].policy
        assert not collector.is_initialized
        with pytest.raises(ValueError, match="reset"):
            collector.collect(n_episode=1)
        with pytest.raises(ValueError, match="Incomplete replay write"):
            collector.reset_env()
        collector.reset()
        collector.collect(n_episode=1)
        np.testing.assert_array_equal(collector.buffer[:].policy.episode.valid, [1, 1])

    @staticmethod
    @pytest.mark.parametrize("episode", [True, False])
    @pytest.mark.parametrize("observer_first", [True, False])
    def test_hooks_require_consistent_fields(episode: bool, observer_first: bool) -> None:
        outputs = [None, {"target": np.ones(1)}]
        hook = Mock(side_effect=outputs if observer_first else outputs[::-1])
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(1),
            on_episode_done_hook=hook if episode else None,
            on_step_hook=None if episode else hook,
        )
        collector.collect(n_episode=1, reset_before_collect=True)
        with pytest.raises(ValueError, match="same fields"):
            collector.collect(n_episode=1)
        if episode:
            with pytest.raises(ValueError, match="Incomplete replay write"):
                collector.reset_env()
        else:
            assert len(collector.buffer) == 1
            collector.reset_env()

    @staticmethod
    @pytest.mark.parametrize("reset", [True, False])
    def test_episode_hook_rejects_lossy_cast_even_after_reset(reset: bool) -> None:
        values = iter([np.array([1]), np.array([0.75])])
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(1),
            on_episode_done_hook=lambda _: {"target": next(values)},
        )
        collector.collect(n_episode=1, reset_before_collect=True)
        if reset:
            collector.reset()
        with pytest.raises(ValueError, match="dtypes"):
            collector.collect(n_episode=1)
        with pytest.raises(ValueError, match="Incomplete replay write"):
            collector.reset_env()

    @staticmethod
    def test_step_hook_cannot_overwrite_policy_data() -> None:
        class PolicyWithStep(MaxActionPolicy):
            def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
                return Batch(act=np.ones(1), policy=Batch(step=np.array([3])))

        env = MoveToRightEnv(1)
        collector = Collector[CollectStats](
            PolicyWithStep(), env, on_step_hook=lambda step: {"target": step.rew}
        )
        with pytest.raises(ValueError, match="reserved"):
            collector.collect(n_step=1, reset_before_collect=True)
        assert env.steps == len(collector.buffer) == 0

    @staticmethod
    def test_step_hook_rejects_broadcast_before_writing() -> None:
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            DummyVectorEnv([lambda: MoveToRightEnv(2)] * 3),
            on_step_hook=lambda _: {"teacher": np.array([7.0])},
        )
        with pytest.raises(ValueError, match="teacher"):
            collector.collect(n_step=3, reset_before_collect=True)
        assert len(collector.buffer) == 0

    @staticmethod
    @pytest.mark.parametrize("collector_cls", [Collector, AsyncCollector])
    def test_stats_do_not_require_full_episode_in_replay(collector_cls: type[Collector]) -> None:
        env = DummyVectorEnv([lambda: MoveToRightEnv(5)])
        collector = collector_cls(MaxActionPolicy(), env, ReplayBuffer(2))
        stats = collector.collect(n_episode=1, reset_before_collect=True)
        np.testing.assert_array_equal(stats.lens, [5])
        np.testing.assert_array_equal(stats.returns, [1])

    @staticmethod
    def test_episode_hook_requires_full_episode_in_replay() -> None:
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(5),
            ReplayBuffer(2),
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        with pytest.raises(ValueError, match="full episode"):
            collector.collect(n_episode=1, reset_before_collect=True)

    @staticmethod
    def test_on_step_hook_returns_only_extra_fields() -> None:
        def hook(step: StepHookInput) -> dict[str, np.ndarray]:
            step.env_id[:] = 99
            step.terminated[:] = False
            step.rew[:] = 7
            return {"teacher": step.rew}

        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(3),
            ReplayBuffer(5),
            on_step_hook=hook,
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        stats = collector.collect(n_episode=1, reset_before_collect=True)
        assert stats.n_collected_steps == 3
        batch = collector.buffer[:]
        np.testing.assert_array_equal(batch.policy.step.teacher, [7, 7, 7])
        np.testing.assert_array_equal(batch.info.env_id, [0, 0, 0])
        np.testing.assert_array_equal(batch.terminated, [False, False, True])
        np.testing.assert_array_equal(batch.rew, [0, 0, 1])
        np.testing.assert_allclose(batch.policy.episode.mc_return_to_go, [0.99**2, 0.99, 1])

    @staticmethod
    def test_episode_mc_hook() -> None:
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(5),
            ReplayBuffer(5),
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        collector.collect(n_episode=1, reset_before_collect=True)
        collected_batch = collector.buffer[:]
        return_to_go = collected_batch.policy.episode.mc_return_to_go
        full_return = collected_batch.policy.episode.full_episode_mc_return
        assert np.array_equal(return_to_go, episode_mc_return_to_go(collected_batch.rew))
        assert np.array_equal(full_return, np.ones(5) * return_to_go[0])

    @staticmethod
    def test_merged_episode_hooks_combine_non_overlapping_results() -> None:
        episode_batch = cast(RolloutBatchProtocol, Batch())
        first_value = np.array([1.0])
        second_value = np.array([2.0])

        merged_hook = EpisodeRolloutHookMerged(
            lambda _: {"first": first_value},
            lambda _: {"second": second_value},
        )

        result = merged_hook(episode_batch)

        assert result is not None
        assert set(result) == {"first", "second"}
        assert np.array_equal(result["first"], first_value)
        assert np.array_equal(result["second"], second_value)

    @staticmethod
    def test_merged_episode_hooks_reject_overlapping_results() -> None:
        episode_batch = cast(RolloutBatchProtocol, Batch())
        calls: list[str] = []

        def first_hook(episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray]:
            calls.append("first")
            return {"shared": np.array([1.0])}

        def second_hook(episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray]:
            calls.append("second")
            return {"shared": np.array([2.0])}

        merged_hook = EpisodeRolloutHookMerged(first_hook, second_hook)

        with pytest.raises(KeyError, match="shared"):
            merged_hook(episode_batch)

        assert calls == ["first", "second"]


class _ClockWithBackwardWallTime:
    def __init__(self) -> None:
        self.wall_times = iter([10.0, 9.0])
        self.monotonic_times = iter([20.0, 21.5])

    def time(self) -> float:
        return next(self.wall_times)

    def monotonic(self) -> float:
        return next(self.monotonic_times)

    @staticmethod
    def sleep(seconds: float) -> None:
        pass


def test_collector_uses_monotonic_time_for_collect_duration(
    collector_with_single_env: Collector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collector_module, "time", _ClockWithBackwardWallTime())

    collect_stats = collector_with_single_env.collect(n_step=3)

    assert collect_stats.collect_time == 1.5
    assert collect_stats.collect_speed == 2.0
