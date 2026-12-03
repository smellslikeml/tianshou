"""Group Relative Policy Optimization (GRPO) and its length/σ-unbiased variant Dr. GRPO.

References:
    - GRPO: Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning
      in Open Language Models", arXiv:2402.03300 (2024). Advantage is the outcome
      reward normalized within a group of G rollouts that share the same initial
      observation: A_i = (r_i - mean_g) / std_g.
    - Dr. GRPO: Liu et al., "Understanding R1-Zero-Like Training: A Critical
      Perspective", arXiv:2503.20783 (2025). Drops the 1/std_g division
      (``advantage_normalization="none"``) and the per-sequence length
      normalization; with the default global-mean reduction used here, setting
      ``advantage_normalization="none"`` yields the Dr. GRPO estimator.
    - Asymmetric clipping (optional, from DAPO, arXiv:2503.14476): pass
      ``eps_clip_low`` different from ``eps_clip`` to use
      clamp(ratio, 1 - eps_clip_low, 1 + eps_clip); with the default
      ``eps_clip_low=None`` (== eps_clip) the clipping is exactly PPO's.

The algorithm is critic-free: advantages come from group-relative outcome
returns, not a value function.

Collector contract: the buffer must contain whole episodes, ordered so that each
window of ``group_size`` consecutive episodes shares the same initial observation
(the "prompt"). Rewards are treated as outcome-level signals: each episode's
score is its discounted return, and the resulting group-relative advantage is
broadcast to every step of that episode.
"""

from typing import cast

import numpy as np
import torch

from tianshou.algorithm import A2C, PPO
from tianshou.algorithm.modelfree.a2c import A2CTrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, SequenceSummaryStats, to_torch_as
from tianshou.data.types import LogpOldProtocol, RolloutBatchProtocol


class GRPOTrainingStats(A2CTrainingStats):
    """GRPO has no critic; vf fields are kept (as zeros) for API compatibility."""


class GRPO(PPO):
    """Group Relative Policy Optimization with Dr. GRPO switches.

    ``advantage_normalization="group-std"`` reproduces vanilla GRPO
    (arXiv:2402.03300 Eq. 3); ``"none"`` reproduces Dr. GRPO
    (arXiv:2503.20783), which divides the advantage by neither the group
    standard deviation nor the response length.
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        optim: OptimizerFactory,
        group_size: int,
        advantage_normalization: str = "group-std",
        eps_clip: float = 0.2,
        eps_clip_low: float | None = None,
        dual_clip: float | None = None,
        ent_coef: float = 0.0,
        max_grad_norm: float | None = None,
        max_batchsize: int = 256,
        gamma: float = 1.0,
    ) -> None:
        """
        :param group_size: number G of consecutive episodes per group that share
            the same initial observation.
        :param advantage_normalization: "group-std" (vanilla GRPO) or "none"
            (Dr. GRPO).
        :param eps_clip: upper clipping bound (and both bounds when
            ``eps_clip_low`` is None), as in PPO.
        :param eps_clip_low: optional lower clipping bound for the asymmetric
            DAPO-style clip; defaults to ``eps_clip`` for the exact PPO clip.
        :param gamma: discount used when reducing each episode's rewards to its
            outcome score. The GRPO papers use undiscounted outcome rewards,
            which corresponds to the default gamma=1.0.
        """
        assert group_size >= 1, f"group_size must be >= 1, got {group_size}"
        assert advantage_normalization in ("group-std", "none"), (
            f"advantage_normalization must be 'group-std' or 'none', got {advantage_normalization!r}"
        )
        # A critic is required by the A2C/PPO constructor but never used by GRPO;
        # a detached 1-parameter module satisfies the interface without training.
        dummy_critic = torch.nn.Linear(1, 1)
        for p_ in dummy_critic.parameters():
            p_.requires_grad_(False)
        super().__init__(
            policy=policy,
            critic=dummy_critic,
            optim=optim,
            eps_clip=eps_clip,
            dual_clip=dual_clip,
            value_clip=False,
            advantage_normalization=False,  # group normalization happens in _preprocess_batch
            vf_coef=0.0,
            ent_coef=ent_coef,
            max_grad_norm=max_grad_norm,
            max_batchsize=max_batchsize,
            gamma=gamma,
        )
        self.group_size = group_size
        self.grpo_advantage_normalization = advantage_normalization
        self.eps_clip_low = eps_clip if eps_clip_low is None else eps_clip_low

    # ---- advantage computation -------------------------------------------

    def _episode_scores(self, batch: RolloutBatchProtocol) -> tuple[list[float], np.ndarray]:
        """Return per-episode discounted returns and a per-step episode id array.

        Episodes are delimited by ``done``. Assumes the whole buffer segment is
        aligned to episode starts (the collector contract above).
        """
        rew = np.asarray(batch.rew, dtype=np.float64).flatten()
        done = np.asarray(batch.done, dtype=bool).flatten()
        ep_ids = np.zeros(len(rew), dtype=np.int64)
        scores: list[float] = []
        current, ep = 0.0, 0
        for t in range(len(rew)):
            current = rew[t] + self.gamma * current
            ep_ids[t] = ep
            if done[t]:
                scores.append(current)
                current, ep = 0.0, ep + 1
        if not done[-1]:
            scores.append(current)  # trailing partial episode
        return scores, ep_ids

    def _group_advantages(self, scores: list[float]) -> np.ndarray:
        """Group-relative advantage per episode.

        Groups are consecutive windows of ``group_size`` episodes. Vanilla GRPO
        divides by the group std (biased, ddof=0 as in the paper's
        implementation); Dr. GRPO subtracts the mean only.
        """
        g = self.group_size
        n_groups = -(-len(scores) // g)  # ceil; a trailing short group uses its own stats
        adv = np.zeros(len(scores), dtype=np.float64)
        for k in range(n_groups):
            chunk = np.asarray(scores[k * g : (k + 1) * g])
            mean = chunk.mean()
            if self.grpo_advantage_normalization == "group-std":
                std = chunk.std()  # ddof=0
                adv[k * g : (k + 1) * g] = (chunk - mean) / (std + self._eps)
            else:  # Dr. GRPO
                adv[k * g : (k + 1) * g] = chunk - mean
        return adv

    # ---- tianshou v2 hooks -------------------------------------------------

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> LogpOldProtocol:
        scores, ep_ids = self._episode_scores(batch)
        ep_adv = self._group_advantages(scores)
        step_adv = ep_adv[ep_ids]
        batch.adv = to_torch_as(step_adv, batch.v_s if batch.v_s is not None else batch.rew)
        batch.act = to_torch_as(batch.act, batch.adv)
        logp_old = []
        with torch.no_grad():
            for minibatch in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                logp_old.append(self.policy(minibatch).dist.log_prob(minibatch.act))
            batch.logp_old = torch.cat(logp_old, dim=0).flatten()
        return cast(LogpOldProtocol, batch)

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: LogpOldProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> GRPOTrainingStats:
        losses, clip_losses, ent_losses = [], [], []
        gradient_steps = 0
        split_batch_size = batch_size or -1
        for _ in range(repeat):
            for minibatch in batch.split(split_batch_size, merge_last=True):
                gradient_steps += 1
                advantages = minibatch.adv
                dist = self.policy(minibatch).dist
                ratios = (dist.log_prob(minibatch.act) - minibatch.logp_old).exp().float()
                ratios = ratios.reshape(ratios.size(0), -1).transpose(0, 1)
                surr1 = ratios * advantages
                surr2 = (
                    ratios.clamp(1.0 - self.eps_clip_low, 1.0 + self.eps_clip) * advantages
                )
                if self.dual_clip:
                    clip1 = torch.min(surr1, surr2)
                    clip2 = torch.max(clip1, self.dual_clip * advantages)
                    clip_loss = -torch.where(advantages < 0, clip2, clip1).mean()
                else:
                    clip_loss = -torch.min(surr1, surr2).mean()
                ent_loss = dist.entropy().mean()
                loss = clip_loss - self.ent_coef * ent_loss
                self.optim.step(loss)
                clip_losses.append(clip_loss.item())
                ent_losses.append(ent_loss.item())
                losses.append(loss.item())
        return GRPOTrainingStats(
            loss=SequenceSummaryStats.from_sequence(losses),
            actor_loss=SequenceSummaryStats.from_sequence(clip_losses),
            vf_loss=SequenceSummaryStats.from_sequence([0.0]),
            ent_loss=SequenceSummaryStats.from_sequence(ent_losses),
            gradient_steps=gradient_steps,
        )
