"""Analysis-only hooks for attention, token features and residual updates.

The hooks never alter module outputs.  Attention is recomputed from the same
Q/K/V used by the block (including qk_norm and RoPE).  Global attention is not
materialised as a full [S*P, S*P] tensor: a deterministic query sample is
processed in chunks, while selected queries are retained for visualization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

PATCH_START = 5
SAVE_LAYERS = (0, 12, 23)
SAVE_HEADS = (0, 15)


def _evenly(idx: np.ndarray, n: int) -> np.ndarray:
    idx = np.asarray(idx)
    if len(idx) <= n:
        return idx
    pos = np.linspace(0, len(idx) - 1, n).round().astype(int)
    return idx[np.unique(pos)]


def _cats_from_m(m: np.ndarray) -> dict[str, np.ndarray]:
    m = np.asarray(m, dtype=np.float32)
    return dict(masked=np.flatnonzero(m > 0.99),
                visible=np.flatnonzero(m < 0.01),
                partial=np.flatnonzero((m > 0.01) & (m < 0.99)))


def _selected_patch(m: np.ndarray, n: int = 8) -> dict[str, np.ndarray]:
    return {k: _evenly(v, n) for k, v in _cats_from_m(m).items()}


@dataclass
class SampleContext:
    seq: str
    arm: str
    tier: int
    S: int
    H: int
    W: int
    patch: int
    Hp: int
    Wp: int
    P: int
    m_patch: np.ndarray       # [S,K] soft mask occupancy
    visible_patch: np.ndarray  # [S,K] bool V_vis & ~exclusion
    rgb_paths: list[str]
    frame_ids: list[int]
    selected_n: int = 8
    query_n: int = 512

    @property
    def K(self):
        return self.Hp * self.Wp

    @property
    def m_tokens(self):
        z = np.zeros((self.S, self.P), dtype=np.float32)
        z[:, PATCH_START:] = self.m_patch
        return z

    @property
    def visible_tokens(self):
        z = np.zeros((self.S, self.P), dtype=bool)
        z[:, PATCH_START:] = self.visible_patch
        return z

    def frame_queries(self):
        """Patch indices, same positions for every frame."""
        m = self.m_patch[0]
        cats = _cats_from_m(m)
        q = [ _evenly(v, max(1, self.query_n // 3)) for v in cats.values() if len(v)]
        return np.unique(np.concatenate(q)) if q else np.array([], dtype=int)

    def global_queries(self) -> dict[str, np.ndarray]:
        """Token ids in the flattened [S*P] global layout, special tokens excluded."""
        out = {"masked": [], "visible": [], "partial": []}
        for f in range(self.S):
            for cat, idx in _cats_from_m(self.m_patch[f]).items():
                out[cat].extend((f * self.P + PATCH_START + idx).tolist())
        return {k: _evenly(np.asarray(v, dtype=int), max(1, self.query_n // 3))
                for k, v in out.items() if len(v)}

    def selected(self):
        """Selected queries: frame 0 for frame attention, all frames for global."""
        frame = _selected_patch(self.m_patch[0], self.selected_n)
        # Use frame 0 for the global selected maps too, making the RGB overlay and
        # query location unambiguous; aggregate stats still cover all frames.
        m0 = self.m_patch[0]
        glob = _selected_patch(m0, self.selected_n)
        return dict(frame=frame, global_=glob)


class AttentionCapture:
    def __init__(self, ctx: SampleContext):
        self.ctx = ctx
        self.scale = 1.0
        self.sums: dict[tuple, np.ndarray] = {}
        self.counts: dict[tuple, int] = {}
        self.nq: dict[tuple, int] = {}
        self.selected: dict[str, dict] = {"frame": {}, "global": {}}
        self.frame_patch = ctx.frame_queries()
        self.frame_tok = self.frame_patch + PATCH_START
        self.global_q = ctx.global_queries()
        self.sel = ctx.selected()

    def _acc(self, typ, layer, metric, cat, value, n, heads):
        key = (typ, layer, metric, cat)
        value = np.asarray(value, dtype=np.float64).reshape(heads)
        if key not in self.sums:
            self.sums[key] = np.zeros(heads, dtype=np.float64)
        self.sums[key] += value * int(n)
        self.counts[key] = self.counts.get(key, 0) + int(n)

    @torch.no_grad()
    def __call__(self, module, args, kwargs, output, typ: str, layer: int):
        x = args[0]
        pos = kwargs.get("pos")
        bias = kwargs.get("attn_bias")
        self._dev = x.device
        B, N, C = x.shape
        H, d = module.num_heads, module.head_dim
        qkv = module.qkv(x).reshape(B, N, 3, H, d).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        q, k = module.q_norm(q), module.k_norm(k)
        if module.rope is not None:
            q, k = module.rope(q, pos), module.rope(k, pos)
        q, k = q.float(), k.float()
        bias = bias.float() if bias is not None else None
        if typ == "frame":
            self._frame(q, k, bias, layer)
        else:
            self._global(q, k, bias, layer)
        return output

    def _accumulate(self, typ, layer, p, m_key, vis_key, qm, q_frame):
        """p [B,H,Q,K]; qm [Q]; q_frame [Q] or None; key masks [B,K] or [1,K]."""
        B, H, Q, K = p.shape
        m = m_key[:, None, None, :].expand(B, H, Q, K)
        vk = vis_key[:, None, None, :].expand(B, H, Q, K)
        masked = (p * m).sum(-1)                 # [B,H,Q]
        visible = (p * vk).sum(-1)
        entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
        eff = torch.exp(entropy)
        maxp = p.max(-1).values
        if typ == "frame":
            cross = torch.zeros_like(masked)
            cross_vis = torch.zeros_like(masked)
        else:
            F = self.ctx.S
            frame_ids = torch.arange(F, device=p.device).repeat_interleave(self.ctx.P)
            onehot = torch.nn.functional.one_hot(frame_ids, F).float()
            frame_mass = torch.einsum("bhqk,kf->bhqf", p, onehot)
            qf = (q_frame // self.ctx.P).to(p.device)
            own = frame_mass[:, :, torch.arange(Q, device=p.device), qf]
            cross = 1.0 - own
            vis_frame = torch.einsum("bhqk,kf->bhqf", p * vk, onehot)
            own_vis = vis_frame[:, :, torch.arange(Q, device=p.device), qf]
            # Only visible-key mass outside the query's own frame.  The old
            # ``1 - own_vis`` mixed in masked keys, invisible keys and specials.
            cross_vis = (visible - own_vis).clamp(min=0.0)
        qm_t = torch.as_tensor(qm, device=p.device).float()
        if qm_t.ndim == 1:
            cats = dict(all=torch.ones(Q, dtype=torch.bool, device=p.device),
                        masked=qm_t > 0.99, visible=qm_t < 0.01,
                        partial=(qm_t > 0.01) & (qm_t < 0.99))
        else:
            # Frame attention: qm is [B,Q]; classify every frame independently.
            if qm_t.shape != (B, Q):
                raise ValueError(f"frame qm shape {tuple(qm_t.shape)} != {(B, Q)}")
            cats = dict(all=torch.ones((B, Q), dtype=torch.bool, device=p.device),
                        masked=qm_t > 0.99, visible=qm_t < 0.01,
                        partial=(qm_t > 0.01) & (qm_t < 0.99))
        for cat, cm in cats.items():
            n = int(cm.sum())
            if n == 0:
                continue
            for metric, val in (("masked_key_mass", masked), ("visible_key_mass", visible),
                                ("cross_frame_mass", cross), ("cross_visible_mass", cross_vis),
                                ("attention_entropy", entropy),
                                ("effective_key_count", eff), ("max_prob", maxp)):
                # Average over batch and selected queries, preserving head identity.
                if cm.ndim == 1:
                    vh = val[:, :, cm].mean(dim=(0, 2)).float().cpu().numpy()
                else:
                    vh = (val * cm[:, None, :]).sum(dim=(0, 2)) / float(n)
                    vh = vh.float().cpu().numpy()
                self._acc(typ, layer, metric, cat, vh, n, H)
        self.nq[(typ, layer)] = self.nq.get((typ, layer), 0) + int(Q)

    def _frame(self, q, k, bias, layer):
        B, H, P, d = q.shape
        idx = torch.from_numpy(self.frame_tok).long().to(q.device)
        q_m = torch.from_numpy(self.ctx.m_patch[:, self.frame_patch]).to(q.device).float()
        # Keep one query-mask vector per frame; a dynamic object moves between
        # frames, so frame 0's category cannot be reused for all frames.
        for start in range(0, len(idx), 128):
            qi = idx[start:start + 128]
            qq = q[:, :, qi, :]
            scores = torch.einsum("bhqd,bhkd->bhqk", qq, k) * self.scale
            if bias is not None:
                scores = scores + bias[:, :, 0, :][:, :, None, :]
            p = torch.softmax(scores, dim=-1)
            self._accumulate("frame", layer, p, self._tok_mask(True), self._tok_vis(True),
                             q_m[:, start:start + 128], None)
        if layer in SAVE_LAYERS:
            chunks = [v for v in self.sel["frame"].values() if len(v)]
            if not chunks:
                return
            patch_idx = np.unique(np.concatenate(chunks))
            sel_tok = torch.from_numpy(patch_idx + PATCH_START).long().to(q.device)
            qsel = q[0:1, :, sel_tok, :]
            meta = dict(frame=[0] * len(patch_idx), patch=[int(x) for x in patch_idx])
            cat = []
            for p in patch_idx:
                cat.append("masked" if self.ctx.m_patch[0, p] > .99 else
                           "visible" if self.ctx.m_patch[0, p] < .01 else "partial")
            self._selected("frame", layer, qsel, k[0:1],
                           bias[0:1] if bias is not None else None, meta, cat)

    def _global(self, q, k, bias, layer):
        for cat, idx_np in self.global_q.items():
            if len(idx_np) == 0:
                continue
            idx = torch.from_numpy(idx_np).long().to(q.device)
            mflat = self.ctx.m_tokens.reshape(-1)
            q_m = torch.from_numpy(mflat[idx_np]).to(q.device).float()
            for start in range(0, len(idx), 64):
                qi = idx[start:start + 64]
                qq = q[:, :, qi, :]
                scores = torch.einsum("bhqd,bhkd->bhqk", qq, k) * self.scale
                if bias is not None:
                    scores = scores + bias[:, :, 0, :][:, :, None, :]
                p = torch.softmax(scores, dim=-1)
                self._accumulate("global", layer, p, self._tok_mask(False),
                                 self._tok_vis(False), q_m[start:start + 64], qi)
        if layer in SAVE_LAYERS:
            chunks = [v for v in self.sel["global_"].values() if len(v)]
            if not chunks:
                return
            patch_idx = np.unique(np.concatenate(chunks))
            tok_idx = PATCH_START + patch_idx
            idx = torch.from_numpy(tok_idx).long().to(q.device)
            qsel = q[:, :, idx, :]
            meta = dict(frame=[0] * len(tok_idx), patch=[int(x) for x in patch_idx])
            cat = []
            for p in patch_idx:
                cat.append("masked" if self.ctx.m_patch[0, p] > .99 else
                           "visible" if self.ctx.m_patch[0, p] < .01 else "partial")
            self._selected("global", layer, qsel, k, bias, meta, cat)

    def _tok_mask(self, frame):
        if frame:
            return torch.from_numpy(self.ctx.m_tokens).to(self._dev).float()
        return torch.from_numpy(self.ctx.m_tokens.reshape(-1)).to(self._dev).float()[None]

    def _tok_vis(self, frame):
        if frame:
            return torch.from_numpy(self.ctx.visible_tokens).to(self._dev)
        return torch.from_numpy(self.ctx.visible_tokens.reshape(-1)).to(self._dev)[None]

    def _selected(self, typ, layer, qsel, k, bias, meta, cats):
        if layer not in SAVE_LAYERS:
            return
        H = qsel.shape[1]
        for h in SAVE_HEADS:
            if h >= H:
                continue
            scores = torch.einsum("bqd,bkd->bqk", qsel[:, h], k[:, h]) * self.scale
            if bias is not None:
                scores = scores + bias[:, h, 0, :][:, None, :]
            p = torch.softmax(scores, dim=-1)
            top = torch.topk(p, k=min(16, p.shape[-1]), dim=-1)
            self.selected[typ][f"L{layer}/H{h}"] = dict(
                query=meta, category=cats,
                index=top.indices.cpu().numpy().astype(np.int32),
                prob=top.values.float().cpu().numpy().astype(np.float32))

    def stats(self):
        out = {}
        for (typ, layer, metric, cat), total in self.sums.items():
            n = self.counts[(typ, layer, metric, cat)]
            out.setdefault(typ, {}).setdefault(metric, {}).setdefault(cat, {})[str(layer)] = {
                "mean": (total / max(n, 1)).tolist(), "n": n}
        out["n_queries"] = {f"{k[0]}/L{k[1]}": v for k, v in sorted(self.nq.items())}
        return out


def attach_attention(model, ctx: SampleContext):
    cap = AttentionCapture(ctx)
    agg = model.aggregator
    cap.scale = float(agg.frame_blocks[0].attn.scale)
    handles = []
    for typ, blocks in (("frame", agg.frame_blocks), ("global", agg.global_blocks)):
        for layer, block in enumerate(blocks):
            def hook(module, args, kwargs, output, typ=typ, layer=layer):
                return cap(module, args, kwargs, output, typ, layer)
            handles.append(block.attn.register_forward_hook(hook, with_kwargs=True))
    return cap, handles


class FeatureCapture:
    def __init__(self, ctx: SampleContext):
        self.ctx = ctx
        self.stats: dict[str, dict] = {}
        self.selected: dict[str, np.ndarray] = {}
        self._block_input: dict[tuple, torch.Tensor] = {}
        self._handles = []
        self._sel_patch = _selected_patch(ctx.m_patch[0], 4)

    def _norm(self, x, has_special):
        if x.ndim != 3:
            return None
        if x.shape[0] == self.ctx.S and x.shape[1] in (self.ctx.K, self.ctx.P):
            z = x
        elif x.shape[0] == 1 and x.shape[1] == self.ctx.S * self.ctx.P:
            z = x.view(self.ctx.S, self.ctx.P, -1)
        elif x.shape[0] == self.ctx.S * 1 and x.shape[1] == self.ctx.P:
            z = x
        else:
            return None
        expected = self.ctx.P if has_special else self.ctx.K
        if z.shape[1] != expected:
            return None
        return z

    def _cats(self, has_special):
        m = self.ctx.m_tokens if has_special else self.ctx.m_patch
        # Keep the frame axis: the same spatial patch is not necessarily masked in
        # every frame of a dynamic sequence.
        return dict(all=np.ones(m.shape, dtype=bool),
                    masked=m > .99, visible=m < .01,
                    partial=(m > .01) & (m < .99))

    @torch.no_grad()
    def _tokens(self, label, x, has_special):
        z = self._norm(x, has_special)
        if z is None:
            return
        m = self.ctx.m_tokens[0] if has_special else self.ctx.m_patch[0]
        cats = self._cats(has_special)
        norm = torch.linalg.vector_norm(z.float(), dim=-1)
        d = self.stats.setdefault(label, {})
        for cat, cm in cats.items():
            vals = norm[cm]
            d.setdefault(cat, {})["norm"] = dict(
                mean=float(vals.mean()), std=float(vals.std()),
                median=float(vals.median()), n=int(vals.numel()))
        # Selected vectors only from frame 0.
        vecs, meta = [], []
        off = PATCH_START if has_special else 0
        for cat, idx in self._sel_patch.items():
            if len(idx):
                take = torch.from_numpy(idx + off).long().to(z.device)
                vecs.append(z[0, take].float())
                meta.extend([(cat, int(i)) for i in idx])
        if vecs:
            self.selected[label] = torch.cat(vecs, 0).float().cpu().numpy().astype(np.float16)
            self.selected[label + "/meta"] = np.asarray(meta, dtype=object)

    @torch.no_grad()
    def _residual(self, key, delta, which):
        inp = self._block_input.get(key)
        if inp is None:
            return
        z = self._norm(delta, True)
        if z is None or z.shape != inp.shape:
            return
        ratio = torch.linalg.vector_norm(z, dim=-1) / (
            torch.linalg.vector_norm(inp, dim=-1) + 1e-9)
        d = self.stats.setdefault(f"residual/{key[0]}/L{key[1]}", {})
        cats = self._cats(True)
        for cat, cm in cats.items():
            vals = ratio[cm]
            d.setdefault(cat, {})[which] = dict(
                mean=float(vals.mean()), median=float(vals.median()), n=int(vals.numel()))
        vec = []
        for cat, idx in self._sel_patch.items():
            if len(idx):
                vec.append(ratio[0, torch.from_numpy(idx + PATCH_START).long().to(ratio.device)])
        if vec:
            d.setdefault("selected", {})[which] = torch.cat(vec).float().cpu().numpy().astype(np.float32)

    def attach(self, model):
        agg = model.aggregator

        def patch_hook(module, args, output):
            t = output.get("x_norm_patchtokens") if isinstance(output, dict) else output
            if t is not None:
                self._tokens("feature/patch_embed", t, False)

        self._handles.append(agg.patch_embed.register_forward_hook(patch_hook))
        if agg.mask_encoder is not None:
            for name in ("gamma_proj", "beta_proj"):
                mod = getattr(agg.mask_encoder, name, None)
                if mod is None:
                    continue
                def film_hook(module, args, output, name=name):
                    z = output.permute(0, 2, 3, 1).reshape(self.ctx.S, self.ctx.K, -1)
                    self._tokens(f"film/{name}", z, False)
                self._handles.append(mod.register_forward_hook(film_hook))
        for typ, blocks in (("frame", agg.frame_blocks), ("global", agg.global_blocks)):
            for layer, block in enumerate(blocks):
                key = (typ, layer)

                def pre(module, args, kwargs, key=key):
                    z = self._norm(args[0], True)
                    if z is not None:
                        self._block_input[key] = z.float()

                def out(module, args, kwargs, output, key=key):
                    self._tokens(f"block/{key[0]}/L{key[1]}", output, True)

                self._handles.append(block.register_forward_pre_hook(pre, with_kwargs=True))
                self._handles.append(block.register_forward_hook(out, with_kwargs=True))
                self._handles.append(block.ls1.register_forward_hook(
                    lambda m, a, o, key=key: self._residual(key, o, "attn")))
                self._handles.append(block.ls2.register_forward_hook(
                    lambda m, a, o, key=key: self._residual(key, o, "mlp")))
        return self

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


class ModulationCapture:
    """Actual FiLM response for one fixed input/mask, not just weights."""

    def __init__(self, ctx: SampleContext):
        self.ctx = ctx
        self.pre = None
        self.result = None
        self._handles = []

    @torch.no_grad()
    def _pre(self, module, args, kwargs):
        # MaskEncoder.forward(pixel_mask, patch_tokens)
        if len(args) >= 2:
            self.pre = (args[0].detach(), args[1].detach())

    @torch.no_grad()
    def _post(self, module, args, kwargs, output):
        if self.pre is None:
            return
        pixel_mask, x = self.pre
        gamma = module.gamma_proj(pixel_mask)
        beta = module.beta_proj(pixel_mask)
        S, C, Hp, Wp = gamma.shape
        K = Hp * Wp
        gamma = gamma.permute(0, 2, 3, 1).reshape(S, K, C).float()
        beta = beta.permute(0, 2, 3, 1).reshape(S, K, C).float()
        x = x.reshape(S, K, C).float()
        scale = 1.0 + gamma
        delta = gamma * x + beta
        xnorm = torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-9)
        dnorm = torch.linalg.vector_norm(delta, dim=-1)
        rel = dnorm / xnorm
        # Cosine between the FiLM-modulated token and the original token direction.
        cos = (x * (x + delta)).sum(-1) / (
            torch.linalg.vector_norm(x, dim=-1) *
            torch.linalg.vector_norm(x + delta, dim=-1).clamp_min(1e-9))
        m = torch.from_numpy(self.ctx.m_patch).to(gamma.device).float()
        result = dict(
            shape=[S, K, C],
            gamma=dict(mean=float(gamma.mean()), std=float(gamma.std()),
                       abs_mean=float(gamma.abs().mean()), max_abs=float(gamma.abs().max())),
            beta=dict(mean=float(beta.mean()), std=float(beta.std()),
                      abs_mean=float(beta.abs().mean()), max_abs=float(beta.abs().max())),
            scale=dict(mean=float(scale.mean()), std=float(scale.std()),
                       min=float(scale.min()), max=float(scale.max())),
            delta_norm=dict(mean=float(dnorm.mean()), median=float(dnorm.median()),
                            max=float(dnorm.max())),
            relative_change=dict(mean=float(rel.mean()), median=float(rel.median()),
                                 q90=float(torch.quantile(rel, 0.9)), max=float(rel.max())),
            cosine=dict(mean=float(cos.mean()), median=float(cos.median()),
                        q10=float(torch.quantile(cos, 0.1))),
            channel_abs_gamma=gamma.abs().mean(dim=(0, 1)).float().cpu().numpy().astype(np.float32),
            channel_abs_beta=beta.abs().mean(dim=(0, 1)).float().cpu().numpy().astype(np.float32),
            channel_delta_norm=dnorm.mean(dim=(0, 1)).float().cpu().numpy().astype(np.float32),
        )
        cats = dict(all=torch.ones_like(m, dtype=torch.bool),
                    masked=m > .99, visible=m < .01,
                    partial=(m > .01) & (m < .99))
        for cat, cm in cats.items():
            if cm.any():
                result[cat] = dict(
                    m_mean=float(m[cm].mean()),
                    relative_change_mean=float(rel[cm].mean()),
                    relative_change_median=float(rel[cm].median()),
                    cosine_mean=float(cos[cm].mean()),
                    delta_norm_mean=float(dnorm[cm].mean()),
                    n=int(cm.sum()))
        # Binned response to the continuous occlusion fraction.
        bins = [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0001]
        result["by_mask_bin"] = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            cm = (m >= lo) & (m < hi)
            if cm.any():
                result["by_mask_bin"][f"{lo:.2f}-{hi:.2f}"] = dict(
                    n=int(cm.sum()), m_mean=float(m[cm].mean()),
                    relative_change_mean=float(rel[cm].mean()),
                    cosine_mean=float(cos[cm].mean()))
        # Selected patches: preserve actual gamma/beta vectors for inspection.
        sel = _selected_patch(self.ctx.m_patch[0], 8)
        gsel, bsel, meta = [], [], []
        for cat, idx in sel.items():
            if len(idx):
                take = torch.from_numpy(idx).long().to(gamma.device)
                gsel.append(gamma[0, take]); bsel.append(beta[0, take])
                meta.extend([(cat, int(i)) for i in idx])
        result["selected_gamma"] = torch.cat(gsel, 0).float().cpu().numpy().astype(np.float16) if gsel else np.zeros((0, C), np.float16)
        result["selected_beta"] = torch.cat(bsel, 0).float().cpu().numpy().astype(np.float16) if bsel else np.zeros((0, C), np.float16)
        result["selected_meta"] = np.asarray(meta, dtype=object)
        self.result = result

    def attach(self, model):
        me = model.aggregator.mask_encoder
        if me is None:
            return self
        self._handles.append(me.register_forward_pre_hook(self._pre, with_kwargs=True))
        self._handles.append(me.register_forward_hook(self._post, with_kwargs=True))
        return self

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def attach_features(model, ctx: SampleContext):
    return FeatureCapture(ctx).attach(model)


def attach_modulation(model, ctx: SampleContext):
    return ModulationCapture(ctx).attach(model)


def close_handles(handles):
    for h in handles:
        h.remove()

