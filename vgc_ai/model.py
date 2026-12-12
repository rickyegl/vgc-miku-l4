"""Entity Transformer with an autoregressive 2v2 action head (~10.3M parameters).

Inputs are the 13-token observations of `vgc_ai.tokenizer`. One shared
pre-norm Transformer trunk (SwiGLU FFN, PyTorch SDPA attention) encodes

* the **actor** observation (the player's own fog-of-war view) for the
  policy heads, and
* the **critic** observation (own view + the foe's true tokens) for the
  value heads — either via a full trunk pass (`value`) or a fast 1-block
  truth-refinement pass over the actor's hidden states (`value_from_actor`).

Because the policy heads read only the actor pass, hidden opponent
information can change the value but never the policy logits
(`tests/test_fog_of_war.py`).

Policy factorisation, for a move request in doubles:

    pi(a0, a1 | s) = pi_0(a0 | s) * pi_1(a1 | s, emb(a0))

with exact legality: slot 0 uses the engine's factored mask, slot 1 the
engine's pairing mask given a0 (`VecEnv.pair_mask`), so double switches to
one Pokemon and double Mega Evolution never get probability. Action scores
use the bilinear decomposition of the inner product over (user, move, target,
switch, static) parts, avoiding materialising a (B, 47, d) tensor. Team
preview (bring 4, lead 2) is one 360-way decision over ordered selections,
scored as per-position terms plus lead-pair and back-pair interactions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tokenizer as tk

NEG = -1e9


@dataclass
class ModelConfig:
    d_model: int = 320
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 832  # dense width; with n_experts>1 each expert uses d_ff_expert ~= 240
    n_experts: int = 4
    expert_cap: int = 3  # per-sample expert capacity out of 13 tokens (4*3=12 active slots, masks absent mons)
    kv_heads: int = 2  # GQA (8Q / 2KV at L4)
    fast_critic: bool = False  # value = 1 block over the actor pass (`value_from_actor`), not a full trunk pass
    n_atoms: int = 51
    species: int = tk.DEFAULT_VOCAB.species
    items: int = tk.DEFAULT_VOCAB.items
    abilities: int = tk.DEFAULT_VOCAB.abilities
    moves: int = tk.DEFAULT_VOCAB.moves
    slot_size: int = 47
    preview_size: int = 360
    # >0: a low-rank move x target interaction in the action head (0 = the original additive head).
    # Its query factor starts at zero, so a checkpoint without it loads with unchanged logits.
    mt_rank: int = 0
    fast_critic_layers: int = 1  # number of trailing trunk blocks run by `value_from_actor` (0 extra params)
    move_meta: bool = False  # >0-safe zero-init projection for move type/category/acc/spread in slots 103..123

    @staticmethod
    def from_engine(**kw) -> "ModelConfig":
        v = tk.Vocab.from_engine()
        return ModelConfig(species=v.species, items=v.items, abilities=v.abilities, moves=v.moves, **kw)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class ExpertChoiceMoE(nn.Module):
    """Per-sample masked Expert-Choice Top-C Sparse MoE SwiGLU.

    Routing is strictly per-sample over the 13 tokens of each battle (zero
    cross-batch coupling, bit-identical at B=1 and B=4096), masks absent
    unbrought tokens so capacity is never wasted on padding, and executes all
    experts in two static-shape `torch.bmm` calls (zero torch.compile breaks).
    """

    def __init__(self, d: int, n_experts: int = 4, d_ff: int = 240, cap: int = 3):
        super().__init__()
        self.n_experts = n_experts
        self.cap = cap
        self.router = nn.Linear(d, n_experts, bias=False)
        self.w12 = nn.Parameter(torch.empty(n_experts, d, 2 * d_ff))
        self.w3 = nn.Parameter(torch.empty(n_experts, d_ff, d))
        nn.init.normal_(self.w12, std=0.02)
        nn.init.normal_(self.w3, std=0.02)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        e = self.n_experts
        c = min(self.cap, t)
        logits = self.router(x).float()  # (B, T, E)
        # Softmax over experts per token, then zero out absent/unbrought tokens.
        scores = F.softmax(logits, dim=-1) * key_mask.unsqueeze(-1).float()  # (B, T, E)
        scores_t = scores.transpose(1, 2)  # (B, E, T)
        gate, idx = torch.topk(scores_t, k=c, dim=-1, sorted=False)  # (B, E, C)
        gate = gate.to(x.dtype)
        # Gather tokens per expert: (B, E, C, d) -> (E, B*C, d)
        gather_idx = idx.reshape(b, e * c, 1).expand(b, e * c, d)
        xe = x.gather(1, gather_idx).view(b, e, c, d).permute(1, 0, 2, 3).reshape(e, b * c, d)
        u, g = torch.bmm(xe, self.w12.to(x.dtype)).chunk(2, dim=-1)
        ye = torch.bmm(F.silu(g) * u, self.w3.to(x.dtype))  # (E, B*C, d)
        ye = ye.view(e, b, c, d).permute(1, 0, 2, 3) * gate.unsqueeze(-1)  # (B, E, C, d)
        out = torch.zeros_like(x)
        out.scatter_add_(1, gather_idx, ye.reshape(b, e * c, d))
        return out


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, kv_heads: int = 2, n_experts: int = 4, expert_cap: int = 3):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads if (kv_heads <= heads and heads % kv_heads == 0) else heads
        self.head_dim = d // heads
        self.n1 = RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * self.kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.n_experts = n_experts
        if n_experts > 1:
            d_ff_e = max(16, (ff * 240) // 832)
            # Round to multiple of 8 for Tensor Cores
            d_ff_e = max(16, ((d_ff_e + 7) // 8) * 8)
            self.ffn = ExpertChoiceMoE(d, n_experts=n_experts, d_ff=d_ff_e, cap=expert_cap)
        else:
            self.w12 = nn.Linear(d, 2 * ff, bias=False)
            self.w3 = nn.Linear(ff, d, bias=False)

    def forward(self, x, key_mask):
        b, t, d = x.shape
        h = self.n1(x)
        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(h).view(b, t, 2, self.kv_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_mask = key_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        h2 = self.n2(x)
        if self.n_experts > 1:
            return x + self.ffn(h2, key_mask)
        u, g = self.w12(h2).chunk(2, dim=-1)
        return x + self.w3(F.silu(g) * u)


class VgcNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        d = cfg.d_model
        self.species = nn.Embedding(cfg.species, d, padding_idx=0)
        self.items = nn.Embedding(cfg.items, d, padding_idx=0)
        self.abilities = nn.Embedding(cfg.abilities, d, padding_idx=0)
        self.moves = nn.Embedding(cfg.moves, d, padding_idx=0)
        self.floats = nn.Linear(tk.TOKEN - tk.ID_SLOTS, d)
        # Field token stores float features (team size, fainted, mega/tera, first 4 side conditions) in slots 0..7.
        self.field_prefix = nn.Linear(tk.ID_SLOTS, d)
        # 0 own, 1 foe (public), 2 foe (truth, critic only), 3 field
        self.kind = nn.Embedding(4, d)
        self.row = nn.Embedding(tk.TOKENS, d)
        self.blocks = nn.ModuleList(Block(d, cfg.n_heads, cfg.d_ff, cfg.kv_heads, cfg.n_experts, cfg.expert_cap) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Linear(2 * d, d)

        # Factored bilinear action representations (no (B, 47, d) dense MLP).
        self.null = nn.Parameter(torch.zeros(d))
        self.a_user = nn.Linear(d, d, bias=False)
        self.a_move = nn.Linear(2 * d + 4, d, bias=False)  # (move emb, user hidden, pp/disabled/bp/prio)
        self.a_target = nn.Linear(d, d, bias=False)
        self.a_switch = nn.Linear(d, d, bias=False)
        self.a_static = nn.Embedding(4 * 8, d)  # kind x gimmick
        self.q0 = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.q1 = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))

        # Team preview.
        self.p_query = nn.Linear(d, d)
        self.p_pos = nn.Parameter(torch.randn(4, d) / math.sqrt(d))
        self.p_lead = nn.Linear(d, d, bias=False)
        self.p_back = nn.Linear(d, d, bias=False)

        # Values: scalar win expectancy in [-1, 1] and a C51 distribution.
        self.v = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.v_dist = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.n_atoms))
        self.register_buffer("atoms", torch.linspace(-1, 1, cfg.n_atoms), persistent=False)

        self.register_buffer("act_kind", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("act_move_slot", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("act_target", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("act_gimmick", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("act_switch", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer(
            "preview_orders", torch.zeros(cfg.preview_size, 4, dtype=torch.long), persistent=False
        )
        # Derived index tables (filled by load_action_table).
        self.register_buffer("idx_move", torch.full((cfg.slot_size,), 4, dtype=torch.long), persistent=False)
        self.register_buffer("idx_target", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("idx_switch", torch.full((cfg.slot_size,), 6, dtype=torch.long), persistent=False)
        self.register_buffer("idx_static", torch.zeros(cfg.slot_size, dtype=torch.long), persistent=False)
        self.register_buffer("rows_arange", torch.arange(tk.TOKENS), persistent=False)
        # The generic float projection never reads the move-meta slots (103..123): they were always 0 before the
        # engine filled them, so `floats` never trained on them, and a checkpoint keeps its exact logits on a
        # wheel that fills them. Only the zero-initialised `move_meta` head (if enabled) reads them.
        fmask = torch.ones(tk.TOKEN - tk.ID_SLOTS)
        fmask[tk.MOVE_TYPE - tk.ID_SLOTS : tk.MOVE_SELF_ALLY + 4 - tk.ID_SLOTS] = 0.0
        self.register_buffer("float_mask", fmask, persistent=False)
        self._tables_loaded = False
        self.apply(self._init)
        # The action tables are non-persistent buffers (they come from the
        # engine, not the checkpoint): load them at construction so every
        # net, including one rebuilt from a checkpoint, can act.
        try:
            self.load_action_table()
        except ImportError:
            pass
        # Registered last so older checkpoints' optimizer state (indexed by parameter order) still lines up.
        if cfg.mt_rank > 0:
            self.mt_move = nn.Linear(d, cfg.mt_rank, bias=False)
            self.mt_target = nn.Linear(d, cfg.mt_rank, bias=False)
            self.mt_query = nn.Linear(d, cfg.mt_rank, bias=False)
            nn.init.normal_(self.mt_move.weight, std=0.02)
            nn.init.normal_(self.mt_target.weight, std=0.02)
            nn.init.zeros_(self.mt_query.weight)  # zero interaction at start: logits equal the additive head's

        if cfg.move_meta:
            self.move_type_emb = nn.Embedding(19, 16, padding_idx=0)
            self.move_cat_emb = nn.Embedding(4, 8, padding_idx=0)
            self.a_move_meta = nn.Linear(16 + 8 + 3, d, bias=False)
            nn.init.normal_(self.move_type_emb.weight, std=0.02)
            nn.init.normal_(self.move_cat_emb.weight, std=0.02)
            with torch.no_grad():
                self.move_type_emb.weight[0].zero_()
                self.move_cat_emb.weight[0].zero_()
            nn.init.zeros_(self.a_move_meta.weight)  # zero logit delta on warm-start from 192M

    _MT_KEYS = ("mt_move.weight", "mt_target.weight", "mt_query.weight")
    _META_KEYS = ("move_type_emb.weight", "move_cat_emb.weight", "a_move_meta.weight")

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def load_action_table(self, table: "tk.ActionTable | None" = None):
        table = table or tk.ActionTable()
        dev = self.act_kind.device
        for name in ("kind", "move_slot", "target", "gimmick", "switch"):
            getattr(self, f"act_{name}").copy_(torch.as_tensor(getattr(table, name), device=dev))
        self.preview_orders.copy_(torch.as_tensor(table.preview_orders, device=dev))
        self.idx_move.copy_(torch.where(self.act_move_slot >= 0, self.act_move_slot, 4))
        self.idx_target.copy_(self.act_target.clamp_min(0))
        self.idx_switch.copy_(torch.where(self.act_switch >= 0, self.act_switch.clamp_max(5), 6))
        self.idx_static.copy_(self.act_kind.clamp_min(0) * 8 + self.act_gimmick.clamp_min(0).clamp_max(7))
        self._tables_loaded = True
        return self

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Checkpoints from before `field_prefix` existed load with it at zero (their field token
        then reads only the float features, as it should)."""
        if "field_prefix.weight" not in state_dict and "floats.weight" in state_dict:
            state_dict = dict(state_dict)
            state_dict["field_prefix.weight"] = torch.zeros_like(self.field_prefix.weight)
            state_dict["field_prefix.bias"] = torch.zeros_like(self.field_prefix.bias)
        if self.cfg.mt_rank > 0 and not any(k in state_dict for k in self._MT_KEYS):
            # A checkpoint from before the move x target term: keep this net's start values (query at zero).
            state_dict = dict(state_dict)
            for k in self._MT_KEYS:
                state_dict[k] = self.state_dict()[k].detach().clone()
        if self.cfg.move_meta and not any(k in state_dict for k in self._META_KEYS):
            state_dict = dict(state_dict)
            for k in self._META_KEYS:
                state_dict[k] = self.state_dict()[k].detach().clone()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # ------------------------------------------------------------------ trunk
    def _embed_tokens(self, tokens: torch.Tensor, row_ids: torch.Tensor):
        field = tokens[..., tk.TOKEN_KIND] > 0.5
        ids = torch.where(field.unsqueeze(-1), 0, tokens[..., : tk.ID_SLOTS].round().long())
        fl = tokens[..., tk.ID_SLOTS :] * self.float_mask.to(tokens.dtype)
        x = (
            self.species(ids[..., tk.SPECIES])
            + self.items(ids[..., tk.ITEM])
            + self.abilities(ids[..., tk.ABILITY])
            + self.moves(ids[..., tk.MOVES : tk.MOVES + 4]).sum(-2)
            + self.floats(fl)
            + self.field_prefix(tokens[..., : tk.ID_SLOTS]) * field.unsqueeze(-1).to(fl.dtype)
        )
        own = tokens[..., tk.OWN] > 0.5
        truth = tokens[..., tk.TRUTH] > 0.5
        kind = torch.where(field, 3, torch.where(own, 0, torch.where(truth, 2, 1)))
        x = x + self.kind(kind) + self.row(row_ids)
        present = (tokens[..., tk.PRESENT] > 0.5) | field
        return x, present

    def _pool(self, h: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        pm = present.unsqueeze(-1).to(h.dtype)
        mean = (h * pm).sum(1) / pm.sum(1).clamp_min(1.0)
        return self.pool(torch.cat([h[:, -1], mean], -1))

    def encode(self, tokens: torch.Tensor):
        """tokens (B, 13, 128) -> hidden (B, 13, d), pooled (B, d)."""
        x, present = self._embed_tokens(tokens, self.rows_arange)
        for blk in self.blocks:
            x = blk(x, present)
        h = self.norm(x)
        return h, self._pool(h, present)

    # ------------------------------------------------------------- values
    def value(self, critic_tokens: torch.Tensor, actor_tokens: torch.Tensor | None = None):
        """Critic value. A fast-critic model needs the matching actor tokens too."""
        if self.cfg.fast_critic:
            if actor_tokens is None:
                raise ValueError("a fast-critic model computes values from the actor pass: pass actor_tokens")
            h, _ = self.encode(actor_tokens)
            return self.value_from_actor(h, actor_tokens, critic_tokens)
        _, g = self.encode(critic_tokens)
        return self.value_from_g(g)

    def value_from_g(self, g: torch.Tensor):
        return torch.tanh(self.v(g).squeeze(-1)), self.v_dist(g)

    def value_from_actor(self, h_actor: torch.Tensor, actor_tokens: torch.Tensor, critic_tokens: torch.Tensor):
        """Fast asymmetric critic: inject ground-truth foe token embeddings into
        the actor's contextualized hidden states and run only the final block.

        Cuts critic trunk FLOPs by `n_layers`x (6x at L4) with 0 extra params
        and exact fog-of-war isolation (actor never reads `critic_tokens`).
        """
        foe_slice = slice(tk.ROWS, 2 * tk.ROWS)
        foe_rows = self.rows_arange[foe_slice]
        truth_emb, foe_present = self._embed_tokens(critic_tokens[:, foe_slice], foe_rows)
        own_present = actor_tokens[:, : tk.ROWS, tk.PRESENT] > 0.5
        field_present = torch.ones((actor_tokens.shape[0], 1), dtype=torch.bool, device=actor_tokens.device)
        present = torch.cat([own_present, foe_present, field_present], 1)
        x = torch.cat(
            [h_actor[:, : tk.ROWS], h_actor[:, foe_slice] + truth_emb.to(h_actor.dtype), h_actor[:, 2 * tk.ROWS :]],
            1,
        )
        k_blk = max(1, min(self.cfg.fast_critic_layers, len(self.blocks)))
        for blk in self.blocks[-k_blk:]:
            x = blk(x, present)
        h_c = self.norm(x)
        return self.value_from_g(self._pool(h_c, present))

    # ------------------------------------------------------------ policy
    @staticmethod
    def _slot_rows(tokens, side: int):
        """Row (0..5, or 6 = none) of the Pokemon in each active slot of `side`."""
        base = side * tk.ROWS
        t = tokens[:, base : base + tk.ROWS]
        act = (t[..., tk.ACTIVE] > 0.5) & (t[..., tk.FAINTED] < 0.5)
        rows = []
        for s in range(2):
            hit = act & (t[..., tk.SLOT + s] > 0.5)
            any_ = hit.any(-1)
            idx = hit.float().argmax(-1)
            rows.append(torch.where(any_, idx, torch.full_like(idx, tk.ROWS)))
        return torch.stack(rows, -1)  # (B, 2)

    def _action_parts(self, h, tokens):
        """The parts of the action representations that do not depend on which slot acts."""
        b, _, d = h.shape
        null = self.null.to(h.dtype).expand(b, 1, d)
        own_h = torch.cat([h[:, : tk.ROWS], null], 1)  # (B, 7, d)
        foe_h = torch.cat([h[:, tk.ROWS : 2 * tk.ROWS], null], 1)
        own_rows = self._slot_rows(tokens, 0)
        foe_rows = self._slot_rows(tokens, 1)
        own_ids = torch.cat(
            [tokens[:, : tk.ROWS, tk.MOVES : tk.MOVES + 4], tokens.new_zeros(b, 1, 4)], 1
        ).round().long()
        # Per-move scalar features already encoded in vgc-tokens: PP (59..63), disabled (63..67), BP (71..75), prio (75..79).
        own_tok = tokens[:, : tk.ROWS]
        m_feats = torch.stack(
            [own_tok[..., 59:63], own_tok[..., 63:67], own_tok[..., 71:75], own_tok[..., 75:79]], -1
        )  # (B, 6, 4, 4)
        own_mfeats = torch.cat([m_feats, tokens.new_zeros(b, 1, 4, 4)], 1)  # (B, 7, 4, 4)
        # Targets: 0 none, 1/2 foe slots, 3/4 own slots (absolute).
        tgt_rows_h = torch.stack(
            [
                null.squeeze(1),
                foe_h.gather(1, foe_rows[:, 0, None, None].expand(b, 1, d)).squeeze(1),
                foe_h.gather(1, foe_rows[:, 1, None, None].expand(b, 1, d)).squeeze(1),
                own_h.gather(1, own_rows[:, 0, None, None].expand(b, 1, d)).squeeze(1),
                own_h.gather(1, own_rows[:, 1, None, None].expand(b, 1, d)).squeeze(1),
            ],
            1,
        )  # (B, 5, d)
        tgt_p = self.a_target(tgt_rows_h)  # (B, 5, d)
        sw_p = self.a_switch(own_h)  # (B, 7, d), index 6 = not a switch
        static = self.a_static(self.idx_static).to(h.dtype)  # (47, d)
        return own_h, own_rows, own_ids, own_mfeats, tgt_p, sw_p, static

    def _slot_parts(self, h, tokens, slot: int, parts=None):
        b, _, d = h.shape
        own_h, own_rows, own_ids, own_mfeats, tgt_p, sw_p, static = (
            parts if parts is not None else self._action_parts(h, tokens)
        )
        user_row = own_rows[:, slot]
        user_h = own_h.gather(1, user_row[:, None, None].expand(b, 1, d)).squeeze(1)  # (B, d)
        user_moves = own_ids.gather(1, user_row[:, None, None].expand(b, 1, 4)).squeeze(1)  # (B, 4)
        user_mf = own_mfeats.gather(1, user_row[:, None, None, None].expand(b, 1, 4, 4)).squeeze(1)  # (B, 4, 4)
        move_e = self.moves(user_moves)  # (B, 4, d)
        move_in = torch.cat([move_e, user_h[:, None].expand(b, 4, d), user_mf.to(move_e.dtype)], -1)
        move_p = self.a_move(move_in)  # (B, 4, d)
        if self.cfg.move_meta:
            own_raw = torch.cat([tokens[:, : tk.ROWS, tk.MOVE_TYPE : tk.MOVE_SELF_ALLY + 4], tokens.new_zeros(b, 1, 20)], 1)
            um = own_raw.gather(1, user_row[:, None, None].expand(b, 1, 20)).squeeze(1)  # (B, 20)
            m_type = um[:, 0:4].round().long().clamp(0, 18)
            m_cat = um[:, 4:8].round().long().clamp(0, 3)
            m_sc = torch.stack([um[:, 8:12], um[:, 12:16], um[:, 16:20]], -1).to(move_p.dtype)  # (B, 4, 3)
            meta_in = torch.cat([self.move_type_emb(m_type).to(move_p.dtype), self.move_cat_emb(m_cat).to(move_p.dtype), m_sc], -1)
            move_p = move_p + self.a_move_meta(meta_in)
        move_p = torch.cat([move_p, move_p.new_zeros(b, 1, d)], 1)  # (B, 5, d), index 4 = not a move
        user_p = self.a_user(user_h)  # (B, d)
        return user_h, user_p, move_p, tgt_p, sw_p, static

    def _bilinear_logits(self, q, user_p, move_p, tgt_p, sw_p, static, mask):
        s_user = (user_p * q).sum(-1, keepdim=True)
        s_move = torch.einsum("bkd,bd->bk", move_p, q)
        s_tgt = torch.einsum("bkd,bd->bk", tgt_p, q)
        s_sw = torch.einsum("bkd,bd->bk", sw_p, q)
        s_stat = torch.einsum("ad,bd->ba", static, q)
        s = s_user + s_move[:, self.idx_move] + s_tgt[:, self.idx_target] + s_sw[:, self.idx_switch] + s_stat
        if self.cfg.mt_rank > 0:
            # Move x target interaction over the 5 x 5 grid (index 4 move / 0 target = none), then gathered to 47.
            s_mt = torch.einsum("bmr,btr,br->bmt", self.mt_move(move_p), self.mt_target(tgt_p), self.mt_query(q))
            s = s + s_mt.flatten(1)[:, self.idx_move * 5 + self.idx_target]
        logits = s / math.sqrt(self.cfg.d_model)
        return logits.float().masked_fill(~mask, NEG)

    def slot0_logits(self, h, g, tokens, mask0, parts=None):
        user0, user_p, move_p, tgt_p, sw_p, static = self._slot_parts(h, tokens, 0, parts)
        q = self.q0(torch.cat([g, user0], -1))
        logits = self._bilinear_logits(q, user_p, move_p, tgt_p, sw_p, static, mask0)
        # Compact (B, 18, d) pack so slot1_logits can reconstruct a0_vec in O(1) without a (B, 47, d) tensor.
        av0 = torch.cat([user_p[:, None], move_p, tgt_p, sw_p], 1)
        return logits, av0

    def slot1_logits(self, h, g, tokens, a0, av0, mask1, parts=None):
        b, _, d = h.shape
        user1, user_p, move_p, tgt_p, sw_p, static = self._slot_parts(h, tokens, 1, parts)
        a0c = a0.clamp_min(0)
        a0_vec = (
            av0[:, 0]
            + av0[:, 1:6].gather(1, self.idx_move[a0c][:, None, None].expand(b, 1, d)).squeeze(1)
            + av0[:, 6:11].gather(1, self.idx_target[a0c][:, None, None].expand(b, 1, d)).squeeze(1)
            + av0[:, 11:18].gather(1, self.idx_switch[a0c][:, None, None].expand(b, 1, d)).squeeze(1)
            + static[a0c]
        )
        q = self.q1(torch.cat([g, user1, a0_vec], -1))
        return self._bilinear_logits(q, user_p, move_p, tgt_p, sw_p, static, mask1)

    def preview_logits(self, h, g, pmask):
        own = h[:, : tk.ROWS]  # (B, 6, d)
        q = self.p_query(g)  # (B, d)
        # per-position score of each Pokemon: (B, 6, 4)
        pos = torch.einsum("bid,jd,bd->bij", own, self.p_pos.to(own.dtype), q) / math.sqrt(self.cfg.d_model)
        lead = torch.einsum("bid,bkd->bik", self.p_lead(own), own) / math.sqrt(self.cfg.d_model)
        back = torch.einsum("bid,bkd->bik", self.p_back(own), own) / math.sqrt(self.cfg.d_model)
        o = self.preview_orders  # (P, 4)
        s = (
            pos[:, o[:, 0], 0]
            + pos[:, o[:, 1], 1]
            + pos[:, o[:, 2], 2]
            + pos[:, o[:, 3], 3]
            + lead[:, o[:, 0], o[:, 1]]
            + back[:, o[:, 2], o[:, 3]]
        )
        return s.float().masked_fill(~pmask, NEG)

    def forward(self, tokens, mask0, pmask):
        """Encode actor tokens, slot-0 and preview logits (the first stage of a decision)."""
        h, g = self.encode(tokens)
        l0, av0 = self.slot0_logits(h, g, tokens, mask0)
        lp = self.preview_logits(h, g, pmask)
        return h, g, l0, av0, lp

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return asdict(self.cfg)
