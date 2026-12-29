"""The price-aware search policy (PPO-trained macro-policy over the game's actions): same network as scripts/rl_lik.py."""
import numpy as np
from .likenv import OBS_DIM, N_ACTIONS
try:
    import torch, torch.nn as nn; HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
    class _NN:
        Module = object
    nn = _NN()


class Policy(nn.Module):
    def __init__(self, h=64):
        super().__init__(); self.body = nn.Sequential(nn.Linear(OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh()); self.pi = nn.Linear(h, N_ACTIONS); self.v = nn.Linear(h, 1)

    def forward(self, obs, legal):
        z = self.body(obs); return self.pi(z).masked_fill(~legal, -1e9), self.v(z).squeeze(-1)


def pad_state_dict(sd):
    """A checkpoint trained with fewer actions: the new logits start at a low bias (rare, not impossible) and zero weights."""
    cur = Policy().state_dict()
    for k in ("pi.weight", "pi.bias"):
        if sd[k].shape[0] < cur[k].shape[0]:
            new = torch.zeros_like(cur[k]); new[:sd[k].shape[0]] = sd[k]
            if k == "pi.bias": new[sd[k].shape[0]:] = -3.0
            sd[k] = new
    return sd


def load_policy(path):
    if not HAVE_TORCH: raise ImportError("the price-aware policy needs torch: pip install 'phylograft[learned]'")
    pol = Policy(); pol.load_state_dict(pad_state_dict(torch.load(path, map_location="cpu"))); pol.eval(); return pol


def policy_actor(pol):
    """A (obs, legal, game) -> action function: the policy's greedy choice."""
    def act(obs, legal, g):
        with torch.no_grad(): logits, _ = pol(torch.as_tensor(np.asarray(obs, np.float32))[None], torch.as_tensor(np.asarray(legal, bool))[None]); return int(logits[0].argmax())
    return act


def hybrid_actor(pol, schedule_name="add4_rep_sprc"):
    """The policy plays until it chooses STOP; from then on the fixed schedule finishes the search (a certified ending:
    accuracy >= the fixed schedule's, cost = the policy's play + the schedule's remaining convergence)."""
    from .likenv import schedule_policy, A_IDX
    act_pol = policy_actor(pol); act_sched = schedule_policy(schedule_name); state = {"handed_over": False}
    def act(obs, legal, g):
        if not state["handed_over"]:
            a = act_pol(obs, legal, g)
            if a != A_IDX["STOP"]: return a
            state["handed_over"] = True
        return act_sched(obs, legal, g)
    return act
