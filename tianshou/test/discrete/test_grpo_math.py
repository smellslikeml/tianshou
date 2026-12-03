"""Math oracles for GRPO/Dr. GRPO (no environments needed).

Covers:
1. Episode scoring (done-delimited returns, gamma).
2. Group-relative advantages: vanilla GRPO (r - mean)/std vs Dr. GRPO (r - mean),
   against hand-computed values.
3. Surrogate identity: with ``eps_clip_low == eps_clip`` the clip loss is
   exactly PPO's -min(surr1, surr2); with an asymmetric ``eps_clip_low`` it is
   the DAPO-style clip. Checked against a hand-computed reference on the same
   tensors, with a stubbed policy and a captured optimizer step.
"""

import numpy as np
import pytest
import torch

from tianshou.algorithm.modelfree.grpo import GRPO


def _make_grpo(advantage_normalization="group-std", eps_clip=0.2, eps_clip_low=None, group_size=4):
    class _Optim:
        def step(self, loss=None):
            _Optim.last = float(loss)

    class _StubPolicy:
        def __call__(self, minibatch):
            mean = torch.zeros_like(minibatch.act)

            class _D:
                def __init__(self, mean):
                    self._n = torch.distributions.Normal(mean, torch.ones_like(mean))

                def log_prob(self, a):
                    return self._n.log_prob(a).sum(-1)

                def entropy(self):
                    return self._n.entropy().sum(-1)

            class _Out:
                dist = _D(mean)

            return _Out()

    grpo = GRPO.__new__(GRPO)  # bypass heavy __init__; set only what the math uses
    grpo.group_size = group_size
    grpo.grpo_advantage_normalization = advantage_normalization
    grpo.eps_clip = eps_clip
    grpo.eps_clip_low = eps_clip if eps_clip_low is None else eps_clip_low
    grpo.dual_clip = None
    grpo.ent_coef = 0.0
    grpo.gamma = 1.0
    grpo._eps = 1e-8
    grpo.optim = _Optim()
    grpo.policy = _StubPolicy()
    return grpo


class _Batch:
    """Minimal batch with the fields the GRPO math touches."""

    def __init__(self, adv, logp_old, act):
        self.adv = adv
        self.logp_old = logp_old
        self.act = act

    def split(self, batch_size, merge_last=True):
        return [self]


def test_episode_scores_done_boundaries():
    grpo = _make_grpo()
    grpo.gamma = 0.5

    class B:
        rew = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        done = np.array([False, True, False, False, True, False])
        v_s = None

    scores, ep_ids = grpo._episode_scores(B())
    # episode 0: steps 0-1 -> 1 + 0.5*1 = 1.5 ; episode 1: steps 2-4 -> 1 + 0.5 + 0.25 = 1.75
    # trailing partial episode (step 5): 1.0
    assert scores == pytest.approx([1.5, 1.75, 1.0])
    assert ep_ids.tolist() == [0, 0, 1, 1, 1, 2]


def test_group_advantages_dr_grpo_hand_values():
    grpo = _make_grpo(advantage_normalization="none", group_size=4)
    scores = [3.0, 1.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0]
    adv = grpo._group_advantages(scores)
    mean0 = 2.0  # (3+1+2+2)/4
    assert adv[:4] == pytest.approx([1.0, -1.0, 0.0, 0.0])  # r - mean0
    assert adv[4:] == pytest.approx([0.0, 0.0, 0.0, 0.0])  # zero-variance group stays 0


def test_group_advantages_vanilla_grpo_hand_values():
    grpo = _make_grpo(advantage_normalization="group-std", group_size=4)
    scores = [3.0, 1.0, 2.0, 2.0]
    adv = grpo._group_advantages(scores)
    mean, std = 2.0, np.std([3.0, 1.0, 2.0, 2.0])  # ddof=0
    expected = (np.array([3.0, 1.0, 2.0, 2.0]) - mean) / (std + 1e-8)
    assert adv == pytest.approx(expected)


def test_vanilla_and_dr_diverge_unless_unit_std():
    scores = [4.0, 0.0, 2.0, 2.0]
    vanilla = _make_grpo("group-std")._group_advantages(scores)
    dr = _make_grpo("none")._group_advantages(scores)
    assert not np.allclose(vanilla, dr)  # std=1.414 -> scaling differs
    # deviations [1,1,-1,-1] -> std exactly 1.0, both variants coincide
    unit = [3.0, 3.0, 1.0, 1.0]
    assert np.allclose(_make_grpo("group-std")._group_advantages(unit), _make_grpo("none")._group_advantages(unit))


@pytest.mark.parametrize("eps_clip,eps_clip_low", [(0.2, None), (0.2, 0.28)])
def test_surrogate_identity_and_asymmetric_clip(eps_clip, eps_clip_low):
    torch.manual_seed(0)
    n = 16
    adv = torch.randn(n).double()
    act = torch.randint(0, 3, (n,)).double()
    logp_old = torch.randn(n).double() * 0.1
    grpo = _make_grpo(eps_clip=eps_clip, eps_clip_low=eps_clip_low)
    batch = _Batch(adv, logp_old, act)
    out = grpo._update_with_batch(batch, batch_size=None, repeat=1)

    # hand reference: stub policy log_prob for integer-valued Normal(0,1) actions;
    # .float() mirrors the ratio cast in the code path (PPO family convention)
    logp_new = torch.distributions.Normal(torch.zeros_like(act), torch.ones_like(act)).log_prob(act).sum(-1)
    ratios = (logp_new.double() - logp_old).exp().float()
    lo = eps_clip if eps_clip_low is None else eps_clip_low
    surr1 = ratios * adv
    surr2 = ratios.clamp(1.0 - lo, 1.0 + eps_clip) * adv
    expected = -torch.min(surr1, surr2).mean().item()
    # entropy bonus is zeroed via ent_coef=0, vf via GRPO design
    assert out.actor_loss.mean == pytest.approx(expected, rel=1e-10, abs=1e-12)
