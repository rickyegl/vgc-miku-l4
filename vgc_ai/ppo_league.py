"""Phase 3: self-play PPO with a league, on pikapro's vectorized environment.

* Two environment halves (double buffering): while one half's battles step
  on the CPU (pikapro releases the GIL), the GPU computes the other half's
  actions.
* Player 0 of every battle is the learner. Player 1 is the learner too
  (`latest_frac`, both seats train) or a frozen league snapshot chosen by
  prioritized fictitious self-play (PFSP, weight (1 - win rate)^p).
* Rewards: +1/-1 terminal from the engine, plus optional potential-based
  HP shaping (coefficient annealed to 0).
* Loss: clipped PPO surrogate, scalar value MSE (+ optional C51 head),
  entropy bonus annealed from `ent_start` to `ent_end`, and a KL "magnet"
  toward an anchor copy of the policy refreshed every `anchor_every`
  updates.

Training state lives in `Trainer` and is saved/restored with `save` /
`load` so a Colab chunk can stop and resume anywhere.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import policy as pol
from . import tokenizer as tk
from .model import ModelConfig, VgcNet
from .muon import MuonWithAdamW, split_muon_adamw_params


@dataclass
class PPOConfig:
    fmt: str = tk.FORMAT
    n_envs: int = 4096  # battles in total, split over `n_buffers` halves
    n_buffers: int = 2
    threads: int | None = None
    horizon: int = 32
    max_turns: int | None = 100
    teams: str | None = None  # directory of team export texts, else random "sets"
    gamma: float = 0.999
    lam: float = 0.95
    epochs: int = 3
    minibatch: int = 8192
    micro_batch: int = 0  # >0: split each minibatch into chunks with gradient accumulation (saves GPU memory)
    anchor_once: bool = True  # anchor (KL magnet) log-probs once per rollout, not once per epoch
    fused_encode: bool = True  # actor and critic tokens through the trunk in one batch
    fast_critic: bool = False  # 1-block asymmetric truth critic over actor h (saves ~40% fwd+bwd FLOPs)
    train_frac: float = 1.0  # <1.0: importance-sampled subset of rollout decisions per epoch
    is_alpha: float = 0.5  # priority exponent |adv|^alpha for importance sampling (0 = uniform)
    fp8: bool = False  # optional torchao dynamic FP8 linear layers on Ada/Hopper CUDA GPUs
    compile_update: bool = False  # torch.compile the per-micro-batch loss (static shapes)
    anchor_chunk: int = 8192  # batch size of the once-per-rollout anchor pass
    optimizer: str = "adamw"  # "adamw", or "muon" (opt-in, not yet benchmarked against AdamW here)
    lr: float = 3e-4
    lr_final: float | None = None  # set: cosine decay from `lr` to this over the schedule window below
    weight_decay: float = 0.0
    clip: float = 0.2
    vf_coef: float = 0.5
    c51_coef: float = 0.5  # >0 trains the 51-atom value distribution too
    hl_gauss_sigma: float = 0.03  # >0 uses HL-Gauss smoothed targets; 0 = 2-bin C51
    max_grad_norm: float = 1.0
    ent_start: float = 0.03
    ent_end: float = 0.005
    total_steps: int = 2_000_000_000  # env steps (battle request rounds) for schedules
    sched_start: int = 0  # env step where the entropy / lr schedules start (e.g. the step a run resumes from)
    kl_alpha: float = 0.02
    anchor_every: int = 100
    anchor_ema: float = 0.99  # >0: copy at the first refresh, then EMA every update (0 = hard copy every anchor_every)
    hp_shaping: float = 0.02
    hp_anneal_steps: int = 200_000_000  # plan: shaping annealed to 0 by 200M steps
    latest_frac: float = 0.75
    snapshot_every: int = 50_000_000
    max_snapshots: int = 32
    league_active: int = 4
    pfsp_power: float = 2.0
    bf16: bool = True
    compile: bool = False
    seed: int = 0
    model: dict = field(default_factory=dict)  # ModelConfig overrides

    def model_config(self) -> ModelConfig:
        kw = dict(self.model)
        if self.fast_critic:
            kw["fast_critic"] = True
        return ModelConfig.from_engine(**kw)


def _autocast(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def load_team_pool(fmt: str, path: str | None):
    if not path:
        return "sets"
    import pikapro.rl as rl

    p = Path(path)
    if p.is_file() and p.suffix == ".json":
        teams = json.loads(p.read_text())
        texts = [t["text"] if isinstance(t, dict) else t for t in (teams["teams"] if isinstance(teams, dict) else teams)]
        pool = rl.teams.from_export_texts(texts, fmt)
    else:
        pool = rl.teams.from_dir(p, fmt)
    if len(pool) == 0:
        raise ValueError(f"no valid teams in {path}: {pool.rejected[:3]}")
    return pool


class League:
    """Frozen snapshots of the learner and the learner's results against them."""

    def __init__(self, cfg: PPOConfig, device):
        self.cfg = cfg
        self.device = device
        self.snaps: list[dict] = []  # {"id", "step", "state" (cpu), "wins", "games"}
        self.loaded: dict[int, VgcNet] = {}
        self.active: list[int] = []

    def add(self, net: VgcNet, step: int):
        state = {k: v.detach().to("cpu", torch.bfloat16 if v.is_floating_point() else v.dtype).clone() for k, v in net.state_dict().items()}
        sid = (self.snaps[-1]["id"] + 1) if self.snaps else 0
        self.snaps.append({"id": sid, "step": step, "state": state, "wins": 0.0, "games": 0.0})
        if len(self.snaps) > self.cfg.max_snapshots:
            self.snaps.pop(0)

    def win_rate(self, s) -> float:
        # Beta(1, 1) prior: a new snapshot starts at 0.5.
        return (s["wins"] + 1.0) / (s["games"] + 2.0)

    def weights(self):
        p = self.cfg.pfsp_power
        w = np.array([(1.0 - self.win_rate(s)) ** p for s in self.snaps], dtype=np.float64) + 1e-3
        return w / w.sum()

    def choose_active(self, rng: np.random.Generator, template: VgcNet):
        """Pick the snapshots used in the next rollout and load them on the device."""
        if not self.snaps:
            self.active = []
            return
        k = min(self.cfg.league_active, len(self.snaps))
        idx = rng.choice(len(self.snaps), size=k, replace=False, p=self.weights())
        self.active = [self.snaps[i]["id"] for i in idx]
        keep = {}
        for sid in self.active:
            net = self.loaded.get(sid)
            if net is None:
                s = self._by_id(sid)
                net = copy.deepcopy(template).to(self.device)
                net.load_state_dict({k: v.to(torch.float32) if v.is_floating_point() else v for k, v in s["state"].items()})
                net.eval().requires_grad_(False)
            keep[sid] = net
        self.loaded = keep

    def _by_id(self, sid):
        for s in self.snaps:
            if s["id"] == sid:
                return s
        raise KeyError(sid)

    def sample_opponents(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """-1 = the learner itself, else a snapshot id from the active set."""
        out = np.full(n, -1, dtype=np.int64)
        if not self.active:
            return out
        use = rng.random(n) >= self.cfg.latest_frac
        w = np.array([(1.0 - self.win_rate(self._by_id(s))) ** self.cfg.pfsp_power + 1e-3 for s in self.active])
        out[use] = rng.choice(self.active, size=int(use.sum()), p=w / w.sum())
        return out

    def record(self, sid: int, learner_score: float):
        for s in self.snaps:
            if s["id"] == sid:
                s["wins"] += learner_score
                s["games"] += 1.0
                return

    def state_dict(self):
        return {"snaps": self.snaps}

    def load_state_dict(self, d):
        self.snaps = d["snaps"]
        self.loaded = {}
        self.active = []


class Half:
    """One environment buffer of the double-buffered collector."""

    def __init__(self, cfg: PPOConfig, n: int, seed: int, teams):
        import pikapro.rl as rl

        self.env = rl.VecEnv(
            cfg.fmt,
            n=n,
            threads=cfg.threads,
            seed=seed,
            observation="tokens",
            opponent="external",
            teams=teams,
            side_randomization=True,
            max_turns=cfg.max_turns,
        )
        self.n = n
        self.out = self.env.reset(seed=seed)
        self.future = None
        self.ep_len = np.zeros(n, dtype=np.int64)


class Trainer:
    def __init__(self, cfg: PPOConfig, device: str | torch.device | None = None, init_state: dict | None = None):
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.net = VgcNet(cfg.model_config()).load_action_table().to(self.device)
        if init_state is not None:
            self.net.load_state_dict(init_state)
        self.anchor = copy.deepcopy(self.net).eval().requires_grad_(False)
        if cfg.fp8 and self.device.type == "cuda":
            try:
                from torchao.float8 import convert_to_float8_training
                convert_to_float8_training(
                    self.net, module_filter_fn=lambda m, fqn: fqn.startswith("blocks.")
                )
            except ImportError:
                pass
        if cfg.optimizer == "muon":
            muon_p, adamw_p = split_muon_adamw_params(self.net)
            self.opt = MuonWithAdamW(
                muon_p, adamw_p, lr=cfg.lr, weight_decay=cfg.weight_decay,
                fused_adamw=(self.device.type == "cuda"),
            )
        else:
            self.opt = torch.optim.AdamW(
                self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-5,
                fused=(self.device.type == "cuda"),
            )
        self.league = League(cfg, self.device)
        self.env_steps = 0
        self.updates = 0
        self.next_snapshot = cfg.snapshot_every
        self.atoms = torch.linspace(-1.0, 1.0, self.net.cfg.n_atoms, device=self.device)
        w = 2.0 / max(1, self.net.cfg.n_atoms - 1)
        self.bin_edges = torch.linspace(-1.0 - w / 2, 1.0 + w / 2, self.net.cfg.n_atoms + 1, device=self.device)
        self.train_forward = self.net
        self._encode_eager = self.net.encode
        if cfg.compile:
            self.net.encode = torch.compile(self.net.encode, dynamic=True)
            self.anchor.encode = torch.compile(self.anchor.encode, dynamic=True)
        self.halves: list[Half] | None = None
        self.pool = ThreadPoolExecutor(max_workers=cfg.n_buffers)
        self.recent = deque(maxlen=2000)  # finished episodes (len, learner score vs who)
        self.metrics: dict = {}

    # --------------------------------------------------------------- envs
    def _make_envs(self):
        cfg = self.cfg
        teams = load_team_pool(cfg.fmt, cfg.teams)
        per = cfg.n_envs // cfg.n_buffers
        self.halves = [Half(cfg, per, cfg.seed * 1000 + 17 * b + self.updates, teams) for b in range(cfg.n_buffers)]
        for h in self.halves:
            h.opp = self.league.sample_opponents(self.rng, h.n)

    # ------------------------------------------------------------ schedules
    def frac(self) -> float:
        start = self.cfg.sched_start
        return min(1.0, max(0.0, (self.env_steps - start) / max(1, self.cfg.total_steps - start)))

    def lr_now(self) -> float:
        cfg = self.cfg
        if cfg.lr_final is None:
            return cfg.lr
        return cfg.lr_final + 0.5 * (cfg.lr - cfg.lr_final) * (1.0 + math.cos(math.pi * self.frac()))

    def _set_lr(self, lr: float):
        if isinstance(self.opt, MuonWithAdamW):
            self.opt.lr = lr
        for g in self.opt.param_groups:
            g["lr"] = lr

    def ent_coef(self) -> float:
        return self.cfg.ent_start + (self.cfg.ent_end - self.cfg.ent_start) * self.frac()

    def hp_coef(self) -> float:
        if self.cfg.hp_shaping <= 0:
            return 0.0
        return self.cfg.hp_shaping * max(0.0, 1.0 - self.env_steps / max(1, self.cfg.hp_anneal_steps))

    # ------------------------------------------------------------- rollout
    def _act(self, h: Half):
        """Actions for one half; returns actions (n,2,2) numpy and training data."""
        out = h.out
        n = h.n
        dev = self.device
        rows = torch.arange(n * 2, device=dev).view(n, 2)
        opp = torch.as_tensor(h.opp, device=dev)
        learner_rows = torch.cat([rows[:, 0], rows[:, 1][opp < 0]])
        groups = [(self.net, learner_rows)]
        for sid, net in self.league.loaded.items():
            groups.append((net, rows[:, 1][opp == sid]))
        with _autocast(dev, self.cfg.bf16):
            act, logp, mask1 = pol.act_env(groups, out.obs, out.masks, out.min_switches, h.env.pair_mask, dev)
        return act, logp, mask1

    def _act_and_value(self, h: Half, obs_t: torch.Tensor):
        """Fused actor+critic encode for learner rows during rollout."""
        out = h.out
        n = h.n
        dev = self.device
        rows = torch.arange(n * 2, device=dev).view(n, 2)
        opp = torch.as_tensor(h.opp, device=dev)
        learner_rows = torch.cat([rows[:, 0], rows[:, 1][opp < 0]])
        crit_learner = tk.critic_tokens_torch(obs_t).view(n * 2, tk.TOKENS, tk.TOKEN)[learner_rows]
        groups = [(self.net, learner_rows)]
        for sid, net in self.league.loaded.items():
            groups.append((net, rows[:, 1][opp == sid]))
        with _autocast(dev, self.cfg.bf16):
            act, logp, mask1, val = pol.act_and_value_env(
                groups, out.obs, out.masks, out.min_switches, h.env.pair_mask, dev, crit_learner,
                fast_critic=self.cfg.fast_critic,
            )
        return act, logp, mask1, val

    @torch.no_grad()
    def _values(self, obs_t: torch.Tensor) -> torch.Tensor:
        """obs_t (n, 2, TOKENS, TOKEN) -> learner critic values (n, 2)."""
        crit = tk.critic_tokens_torch(obs_t)
        n = obs_t.shape[0]
        with _autocast(self.device, self.cfg.bf16):
            # Same critic path as training (the bootstrap value at the end of each rollout).
            v, _ = self.net.value(crit.view(n * 2, tk.TOKENS, tk.TOKEN), obs_t.reshape(n * 2, tk.TOKENS, tk.TOKEN))
        return v.float().view(n, 2)

    def collect(self):
        cfg = self.cfg
        if self.halves is None:
            self._make_envs()
        self.net.eval()
        self.league.choose_active(self.rng, self.net)
        for h in self.halves:
            # Seats of a snapshot that left the active set go back to the learner.
            stale = (h.opp >= 0) & ~np.isin(h.opp, self.league.active)
            h.opp[stale] = -1
        T, dev = cfg.horizon, self.device
        n = cfg.n_envs // cfg.n_buffers * cfg.n_buffers
        B = len(self.halves)
        per = self.halves[0].n
        buf = {
            "obs": torch.zeros(T, n, 2, tk.TOKENS, tk.TOKEN, device=dev),
            "masks": torch.zeros(T, n, 2, self.halves[0].env.mask_width, dtype=torch.bool, device=dev),
            "mask1": torch.zeros(T, n, 2, pol.SLOT, dtype=torch.bool, device=dev),
            "act": torch.zeros(T, n, 2, 2, dtype=torch.long, device=dev),
            "logp": torch.zeros(T, n, 2, device=dev),
            "value": torch.zeros(T, n, 2, device=dev),
            "reward": torch.zeros(T, n, 2, device=dev),
            "done": torch.zeros(T, n, dtype=torch.bool, device=dev),
            "valid": torch.zeros(T, n, 2, dtype=torch.bool, device=dev),
            "learn": torch.zeros(T, n, 2, dtype=torch.bool, device=dev),
            "phi": torch.zeros(T + 1, n, 2, device=dev),
            "reset": torch.zeros(T, n, dtype=torch.bool, device=dev),
        }
        t0 = time.perf_counter()
        self._engine_s = []  # seconds inside env.step (pool threads; overlaps the GPU work of the other half)
        wait_s = 0.0  # seconds the main thread sat waiting for the engine
        for t in range(T):
            for b, h in enumerate(self.halves):
                sl = slice(b * per, (b + 1) * per)
                if h.future is not None:
                    tw = time.perf_counter()
                    h.out = h.future.result()
                    wait_s += time.perf_counter() - tw
                    h.future = None
                    self._after_step(buf, t - 1, sl, h)
                out = h.out
                obs_t = torch.as_tensor(out.obs, device=dev).view(per, 2, tk.TOKENS, tk.TOKEN)
                pre_done = torch.as_tensor(out.done, device=dev)
                valid = torch.as_tensor(out.needs_action, device=dev) & ~pre_done[:, None]
                learn = valid.clone()
                learn[:, 1] &= torch.as_tensor(h.opp < 0, device=dev)
                act, logp, mask1, val = self._act_and_value(h, obs_t)
                buf["obs"][t, sl] = obs_t
                buf["masks"][t, sl] = torch.as_tensor(out.masks, device=dev)
                buf["mask1"][t, sl] = mask1
                buf["act"][t, sl] = torch.as_tensor(act, device=dev)
                buf["logp"][t, sl] = logp.float()
                buf["value"][t, sl] = val
                buf["valid"][t, sl] = valid
                buf["learn"][t, sl] = learn
                buf["reset"][t, sl] = pre_done
                buf["phi"][t, sl] = tk.hp_potential(obs_t.view(per * 2, tk.TOKENS, tk.TOKEN)).view(per, 2)
                act = np.ascontiguousarray(act, dtype=np.int64)
                h.future = self.pool.submit(self._timed_step, h.env, act)
        for b, h in enumerate(self.halves):
            sl = slice(b * per, (b + 1) * per)
            tw = time.perf_counter()
            h.out = h.future.result()
            wait_s += time.perf_counter() - tw
            h.future = None
            self._after_step(buf, T - 1, sl, h)
        # Bootstrap values from the observation after the rollout.
        last = []
        for b, h in enumerate(self.halves):
            obs_t = torch.as_tensor(h.out.obs, device=dev).view(per, 2, tk.TOKENS, tk.TOKEN)
            last.append(self._values(obs_t))
            buf["phi"][T, b * per : (b + 1) * per] = tk.hp_potential(obs_t.view(per * 2, tk.TOKENS, tk.TOKEN)).view(per, 2)
        buf["last_value"] = torch.cat(last, 0)
        steps = T * n
        self.env_steps += steps
        self.metrics["collect_s"] = time.perf_counter() - t0
        self.metrics["env_steps_per_s"] = steps / self.metrics["collect_s"]
        self.metrics["collect_engine_s"] = float(sum(self._engine_s))
        self.metrics["collect_wait_s"] = wait_s
        return buf

    def _timed_step(self, env, act):
        t = time.perf_counter()
        out = env.step(act)
        self._engine_s.append(time.perf_counter() - t)
        return out

    def _after_step(self, buf, t, sl, h: Half):
        out = h.out
        dev = self.device
        buf["reward"][t, sl] = torch.as_tensor(out.reward, device=dev)
        done = torch.as_tensor(out.done, device=dev)
        buf["done"][t, sl] = done
        h.ep_len += 1
        if out.done.any():
            idx = np.nonzero(out.done)[0]
            for e in idx:
                w = int(out.winner[e])
                score = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                sid = int(h.opp[e])
                self.recent.append((int(h.ep_len[e]), score, sid, int(out.end_reason[e])))
                if sid >= 0:
                    self.league.record(sid, score)
            h.ep_len[idx] = 0
            # The next step starts a new episode: pick its opponent now.
            h.opp[idx] = self.league.sample_opponents(self.rng, len(idx))

    # ----------------------------------------------------------------- GAE
    @torch.no_grad()
    def advantages(self, buf):
        cfg = self.cfg
        T = cfg.horizon
        c = self.hp_coef()
        reward = buf["reward"].clone()
        if c > 0:
            phi, phi_next = buf["phi"][:-1], buf["phi"][1:].clone()
            done = buf["done"][:, :, None]
            phi_next = torch.where(done, torch.zeros_like(phi_next), phi_next)
            shaped = c * (cfg.gamma * phi_next - phi)
            # No shaping on the step that resets a finished battle.
            shaped = torch.where(buf["reset"][:, :, None], torch.zeros_like(shaped), shaped)
            reward = reward + shaped
        adv = torch.zeros_like(reward)
        next_v = buf["last_value"].clone()
        next_adv = torch.zeros_like(next_v)
        pend = torch.zeros_like(next_v)
        for t in reversed(range(T)):
            done = buf["done"][t][:, None].expand_as(next_v)
            next_v = torch.where(done, torch.zeros_like(next_v), next_v)
            next_adv = torch.where(done, torch.zeros_like(next_adv), next_adv)
            pend = torch.where(done, torch.zeros_like(pend), pend)
            pend = pend + reward[t]
            valid = buf["valid"][t]
            delta = pend + cfg.gamma * next_v - buf["value"][t]
            a = delta + cfg.gamma * cfg.lam * next_adv
            adv[t] = torch.where(valid, a, torch.zeros_like(a))
            next_v = torch.where(valid, buf["value"][t], next_v)
            next_adv = torch.where(valid, a, next_adv)
            pend = torch.where(valid, torch.zeros_like(pend), pend)
        buf["adv"] = adv
        buf["ret"] = adv + buf["value"]

    # -------------------------------------------------------------- update
    def _c51_target(self, ret):
        if self.cfg.hl_gauss_sigma > 0.0:
            z = ret.clamp(-1.0, 1.0)[:, None]
            cdf = 0.5 * (1.0 + torch.erf((self.bin_edges[None, :] - z) / (math.sqrt(2.0) * self.cfg.hl_gauss_sigma)))
            probs = cdf[:, 1:] - cdf[:, :-1]
            return probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
        z = ret.clamp(-1.0, 1.0)
        n = self.atoms.numel()
        pos = (z + 1.0) / 2.0 * (n - 1)
        lo = pos.floor().long().clamp(0, n - 1)
        hi = (lo + 1).clamp(max=n - 1)
        w_hi = pos - lo.float()
        tgt = torch.zeros(z.shape[0], n, device=z.device)
        tgt.scatter_add_(1, lo[:, None], (1 - w_hi)[:, None])
        tgt.scatter_add_(1, hi[:, None], w_hi[:, None])
        return tgt

    def _micro_loss(self, net, anchor, tokens, crit, masks, mask1, act, old_logp, adv, ret, ent_coef, a_heads, kl_coef, is_w=None):
        """PPO loss of one micro-batch and its stats (a (6,) tensor, no host sync)."""
        cfg = self.cfg
        with _autocast(self.device, cfg.bf16):
            if cfg.fast_critic:
                h_a, g_a = net.encode(tokens)
                logp, entropy, heads, _ = pol.evaluate_logp_from(net, h_a, g_a, tokens, masks, mask1, act)
                v, v_logits = net.value_from_actor(h_a, tokens, crit)
            elif cfg.fused_encode:
                b = tokens.shape[0]
                h_all, g_all = net.encode(torch.cat([tokens, crit], 0))
                logp, entropy, heads, _ = pol.evaluate_logp_from(net, h_all[:b], g_all[:b], tokens, masks, mask1, act)
                v, v_logits = net.value_from_g(g_all[b:])
            else:
                logp, entropy, heads, _ = pol.evaluate_logp(net, tokens, masks, mask1, act)
                v, v_logits = net.value(crit)
            if a_heads is None:
                with torch.no_grad():
                    _, _, a_heads, _ = pol.evaluate_logp(anchor, tokens, masks, mask1, act)
        logp, entropy, v = logp.float(), entropy.float(), v.float()
        ratio = (logp - old_logp).exp()
        s1 = ratio * adv
        s2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
        if is_w is None:
            loss_pi = -torch.min(s1, s2).mean()
            loss_v = F.mse_loss(v, ret.clamp(-1.5, 1.5))
            ent_m = entropy.mean()
        else:
            loss_pi = -(torch.min(s1, s2) * is_w).mean()
            loss_v = ((v - ret.clamp(-1.5, 1.5)).pow(2) * is_w).mean()
            ent_m = (entropy * is_w).mean()
        loss = loss_pi + cfg.vf_coef * loss_v - ent_coef * ent_m
        if cfg.c51_coef > 0:
            tgt = self._c51_target(ret)
            loss = loss + cfg.c51_coef * -(tgt * torch.log_softmax(v_logits.float(), -1)).sum(-1).mean()
        if len(a_heads) == 0:
            kl_a = torch.zeros_like(loss_pi)
        else:
            fl = lambda xs: tuple(x.float() if x.is_floating_point() else x for x in xs)  # noqa: E731
            kl_a = pol.kl_to(fl(a_heads), fl(heads)).mean()
            loss = loss + kl_coef * kl_a
        stats = torch.stack([loss_pi, loss_v, entropy.mean(), (old_logp - logp).mean(), kl_a,
                             ((ratio - 1).abs() > cfg.clip).float().mean()]).detach()
        return loss, stats

    def _anchor_heads(self, flat, chunk):
        """Anchor log-probs (ls0, ls1, lsp) of every learn sample (float32)."""
        cfg = self.cfg
        n = flat["tokens"].shape[0]
        out = None
        with torch.no_grad(), _autocast(self.device, cfg.bf16):
            for c in range(0, n, chunk):
                sl = slice(c, c + chunk)
                _, _, (_, ls0, ls1, lsp), _ = pol.evaluate_logp(
                    self.anchor, flat["tokens"][sl], flat["masks"][sl], flat["mask1"][sl], flat["act"][sl])
                if out is None:
                    out = [torch.empty(n, x.shape[-1], device=x.device, dtype=torch.float32) for x in (ls0, ls1, lsp)]
                for o, x in zip(out, (ls0, ls1, lsp)):
                    o[sl] = x.float()
        return out

    def _flatten(self, buf, idx, chunk=16384):
        """The learn samples as flat (N, ...) tensors, gathered once per update."""
        t, e, p = idx[:, 0], idx[:, 1], idx[:, 2]
        flat = {k: buf[k][t, e, p] for k in ("obs", "masks", "mask1", "act", "logp", "adv", "ret")}
        flat["tokens"] = flat.pop("obs")
        crit = torch.empty_like(flat["tokens"])
        for c in range(0, idx.shape[0], chunk):
            j = idx[c : c + chunk]
            crit[c : c + chunk] = tk.critic_from_pair(flat["tokens"][c : c + chunk], buf["obs"][j[:, 0], j[:, 1], 1 - j[:, 2]])
        flat["crit"] = crit
        flat["preview"] = pol.split_masks(flat["masks"])[0]
        return flat

    def kl_coef(self) -> float:
        """KL-magnet weight. Off until the anchor's first refresh: before it, the anchor is the
        starting network (random weights on a scratch run), and pulling towards it undoes learning."""
        return self.cfg.kl_alpha if self.updates >= self.cfg.anchor_every else 0.0

    def update(self, buf):
        cfg = self.cfg
        dev = self.device
        self.net.train()
        idx = buf["learn"].nonzero(as_tuple=False)  # (N, 3): t, env, player
        N = idx.shape[0]
        if N == 0:
            return
        ent_coef = torch.tensor(self.ent_coef(), device=dev)
        self._set_lr(self.lr_now())
        kl_val = self.kl_coef()
        kl_coef = torch.tensor(kl_val, device=dev)
        keys = ("loss_pi", "loss_v", "entropy", "kl_old", "kl_anchor", "clipfrac")
        acc = torch.zeros(len(keys), device=dev)
        nb = 0
        mb = min(cfg.minibatch, N)
        micro = cfg.micro_batch if 0 < cfg.micro_batch < mb else mb
        flat = self._flatten(buf, idx)
        anchor_all = self._anchor_heads(flat, max(micro, cfg.anchor_chunk)) if (cfg.anchor_once and kl_val > 0.0) else None
        step = self._micro_loss
        compiled_encode = None
        if cfg.compile_update:
            if getattr(self, "_compiled_micro", None) is None:
                self._compiled_micro = torch.compile(self._micro_loss, dynamic=False)
            step = self._compiled_micro
            # One compile boundary: the update's graph traces the eager encode, not the rollout's compiled one.
            compiled_encode, self.net.encode = self.net.encode, self._encode_eager
        use_is = 0.0 < cfg.train_frac < 1.0 and N > mb
        if use_is:
            n_sub = max(mb, int(N * cfg.train_frac) // mb * mb)
            if cfg.is_alpha > 0.0:
                prio = flat["adv"].abs().pow(cfg.is_alpha) + 1e-3
                probs = prio / prio.sum()
            else:
                probs = torch.full((N,), 1.0 / N, device=dev)
        try:
            for _ in range(cfg.epochs):
                if use_is:
                    perm = torch.multinomial(probs, n_sub, replacement=False)
                    # Unbiased importance-sampling weights, clipped for stability and normalized to mean 1.
                    is_all = (1.0 / (N * probs[perm])).clamp(0.25, 4.0)
                    is_all = is_all / is_all.mean()
                else:
                    perm = torch.randperm(N, device=dev)
                    is_all = None
                n_iter = perm.shape[0]
                for s in range(0, n_iter - mb + 1, mb):
                    sel_all = perm[s : s + mb]
                    adv_all = flat["adv"][sel_all]
                    adv_mu, adv_sd = adv_all.mean(), adv_all.std() + 1e-8
                    self.opt.zero_grad(set_to_none=True)
                    for c in range(0, mb, micro):
                        sel = sel_all[c : c + micro]
                        w = sel.shape[0] / mb
                        is_w = is_all[s + c : s + c + micro] if is_all is not None else None
                        if kl_val == 0.0:
                            a_heads = ()
                        elif anchor_all is not None:
                            a_heads = (flat["preview"][sel], anchor_all[0][sel], anchor_all[1][sel], anchor_all[2][sel])
                        else:
                            a_heads = None
                        loss, st = step(self.net, self.anchor, flat["tokens"][sel], flat["crit"][sel], flat["masks"][sel],
                                        flat["mask1"][sel], flat["act"][sel], flat["logp"][sel],
                                        (flat["adv"][sel] - adv_mu) / adv_sd, flat["ret"][sel], ent_coef, a_heads, kl_coef, is_w)
                        (loss * w).backward()
                        acc += w * st
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                    self.opt.step()
                    nb += 1
        finally:
            if compiled_encode is not None:
                self.net.encode = compiled_encode
        del flat, anchor_all
        stats = dict(zip(keys, acc.tolist()))
        self.updates += 1
        # The KL magnet is off until `anchor_every`, where the anchor becomes a copy of the net;
        # with anchor_ema it then trails the net by EMA rather than jumping every anchor_every.
        # (An EMA started at update 0 would still hold a third of the random init at update 100.)
        if cfg.anchor_ema > 0.0 and self.updates > cfg.anchor_every:
            with torch.no_grad():
                for pa, pn in zip(self.anchor.parameters(), self.net.parameters()):
                    pa.lerp_(pn, 1.0 - cfg.anchor_ema)
        elif self.updates % cfg.anchor_every == 0:
            self.anchor.load_state_dict(self.net.state_dict())
        if self.env_steps >= self.next_snapshot:
            self.league.add(self.net, self.env_steps)
            self.next_snapshot += cfg.snapshot_every
        for k in stats:
            stats[k] /= max(1, nb)
        with torch.no_grad():
            ret_all = buf["ret"][buf["learn"]].float()
            val_all = buf["value"][buf["learn"]].float()
            var = ret_all.var()
            ev = float(1.0 - (ret_all - val_all).var() / var) if var > 1e-8 else float("nan")
        stats.update(decisions=N, ent_coef=float(ent_coef), lr=self.lr_now(), kl_coef=float(kl_coef), hp_coef=self.hp_coef(), explained_variance=ev)
        self.metrics.update(stats)

    def iterate(self):
        """One rollout and one PPO update; returns the metrics row."""
        t0 = time.perf_counter()
        buf = self.collect()
        self.advantages(buf)
        t1 = time.perf_counter()
        self.update(buf)
        self.metrics["update_s"] = time.perf_counter() - t1
        self.metrics["iter_s"] = time.perf_counter() - t0
        del buf
        return self.log_row()

    def log_row(self):
        row = {"time": time.time(), "env_steps": self.env_steps, "updates": self.updates, **self.metrics}
        prev = getattr(self, "_last_log", None)
        if prev is not None and row["time"] > prev[0]:
            row["env_steps_per_sec"] = (self.env_steps - prev[1]) / (row["time"] - prev[0])
        self._last_log = (row["time"], self.env_steps)
        row["approx_kl"] = row.get("kl_old")
        if self.device.type == "cuda":
            try:
                row["gpu_util"] = torch.cuda.utilization(self.device)
            except Exception:  # noqa: BLE001 - needs pynvml; optional
                pass
        if self.recent:
            r = np.array(self.recent, dtype=np.float64)
            row["ep_len"] = float(r[:, 0].mean())
            vs = r[:, 2] >= 0
            if vs.any():
                row["win_vs_league"] = float(r[vs, 1].mean())
            row["turn_limit_frac"] = float((r[:, 3] >= 2).mean())
        row["league"] = [{"id": s["id"], "step": s["step"], "win": round(self.league.win_rate(s), 3), "games": s["games"]} for s in self.league.snaps[-8:]]
        return row

    # --------------------------------------------------------- checkpoints
    def state_dict(self):
        return {
            "cfg": asdict(self.cfg),
            "model": self.net.state_dict(),
            "anchor": self.anchor.state_dict(),
            "opt": self.opt.state_dict(),
            "league": self.league.state_dict(),
            "env_steps": self.env_steps,
            "updates": self.updates,
            "next_snapshot": self.next_snapshot,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }

    def save(self, path: str | os.PathLike):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def _opt_state_for_new_params(self, opt_state, model_state):
        """Re-index an AdamW state saved before parameters were added (e.g. `field_prefix`):
        old parameters keep their moments, new ones start fresh."""
        if opt_state.get("kind") == "muon_adamw" or len(opt_state.get("param_groups", [])) != 1:
            return opt_state
        names = [n for n, _ in self.net.named_parameters()]
        old = [n for n in names if n in model_state or n.replace("_orig_mod.", "") in model_state]
        if len(opt_state["param_groups"][0]["params"]) != len(old) or len(old) == len(names):
            return opt_state
        pos = {n: i for i, n in enumerate(names)}
        remap = {o: pos[n] for o, n in zip(opt_state["param_groups"][0]["params"], old)}
        group = dict(opt_state["param_groups"][0], params=list(range(len(names))))
        return {"state": {remap[k]: v for k, v in opt_state["state"].items()}, "param_groups": [group]}

    def load(self, path: str | os.PathLike, load_opt: bool = True):
        d = torch.load(path, map_location=self.device, weights_only=False)
        d["opt"] = self._opt_state_for_new_params(d["opt"], d["model"])
        self.net.load_state_dict(d["model"])
        self.anchor.load_state_dict(d["anchor"])
        if not load_opt:
            pass  # caller requested fresh optimizer moments (e.g. new LR cycle / new head)
        elif isinstance(self.opt, torch.optim.AdamW) and d["opt"].get("kind") == "muon_adamw":
            pass  # a Muon checkpoint resumed with AdamW: keep the weights, start the optimizer fresh
        elif isinstance(self.opt, torch.optim.AdamW):
            fused = [g.get("fused") for g in self.opt.param_groups]
            self.opt.load_state_dict(d["opt"])
            for g, f in zip(self.opt.param_groups, fused):  # a checkpoint from another device keeps this run's choice
                g["fused"] = f
                if f:
                    for q in g["params"]:
                        st = self.opt.state.get(q, {})
                        if "step" in st:
                            st["step"] = st["step"].to(device=q.device, dtype=torch.float32)
        else:
            self.opt.load_state_dict(d["opt"])  # an AdamW checkpoint starts Muon's state fresh
        self.league.load_state_dict(d["league"])
        self.env_steps = d["env_steps"]
        self.updates = d["updates"]
        # A shorter snapshot_every on resume takes effect now, not after the old, longer gap.
        self.next_snapshot = min(d["next_snapshot"], self.env_steps + self.cfg.snapshot_every)
        self.rng.bit_generator.state = d["rng"]
        torch.set_rng_state(d["torch_rng"].cpu())  # map_location may have moved it to the GPU
        self.halves = None  # environments restart from new battles

    def close(self):
        self.pool.shutdown(wait=True)


@torch.no_grad()
def evaluate_builtin(net: VgcNet, opponent: str = "simple_heuristics", battles: int = 512, n: int = 256, seed: int = 12345,
                     teams="sets", greedy: bool = False, device=None, fmt: str = tk.FORMAT, bf16: bool = True):
    """Win rate of `net` (player 0) against a built-in pikapro policy."""
    import pikapro.rl as rl

    device = torch.device(device or next(net.parameters()).device)
    if isinstance(teams, (str, os.PathLike)) and teams != "sets" and Path(teams).exists():
        teams = load_team_pool(fmt, str(teams))  # a team file or directory (e.g. the held-out Reg M-C teams)
    env = rl.VecEnv(fmt, n=n, seed=seed, observation="tokens", opponent=opponent, teams=teams, side_randomization=True, max_turns=100)
    out = env.reset(seed=seed)
    net.eval()
    rows = torch.arange(0, n * 2, 2, device=device)
    wins = ties = games = 0
    while games < battles:
        with _autocast(device, bf16):
            act, _, _ = pol.act_env([(net, rows)], out.obs, out.masks, out.min_switches, env.pair_mask, device, greedy=greedy)
        out = env.step(np.ascontiguousarray(act[:, 0], dtype=np.int64))
        if out.done.any():
            w = out.winner[out.done]
            wins += int((w == 0).sum())
            ties += int((w == 2).sum())
            games += int(out.done.sum())
    return {"opponent": opponent, "games": games, "win_rate": (wins + 0.5 * ties) / max(1, games)}
