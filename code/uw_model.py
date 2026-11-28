"""
UW-Talk2DINO: Underwater open-vocabulary detection built on Talk2DINO.

Novelty vs original Talk2DINO:
1. Text-conditioned GATED CROSS-ATTENTION fusion over DINOv2 attention heads
   (replaces the hard max-head selection AND the heuristic background cleaning).
2. Learnable fusion (lambda, temperature) of the dense similarity map with the
   learned per-class attention prior.
3. Trained with dense box-mask supervision on the underwater domain while both
   backbones (DINOv2, CLIP text) stay frozen -> memory-efficient.

Trainable params: psi (CLIP->DINO projection, init from Talk2DINO weights) +
GatedHeadFusion (~0.6M params).
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedHeadFusion(nn.Module):
    """Text-conditioned gated cross-attention over DINOv2 self-attention heads.

    Inputs:
      head_embs: [B, N, D]  attention-head-pooled visual embeddings
      attn_maps: [B, N, P]  per-head CLS->patch attention maps
      text_emb:  [M, D]     projected class text embeddings (psi(t))
    Output:
      prior: [B, M, P] per-class spatial prior (softly fused attention maps)
      gates: [B, M, N] head gates (for analysis)
    """

    def __init__(self, dim=768, num_heads=12, gate_dim=256, init_tau=1.0, init_beta=0.1):
        super().__init__()
        self.q_proj = nn.Linear(dim, gate_dim)
        self.k_proj = nn.Linear(dim, gate_dim)
        self.scale = gate_dim ** -0.5
        # temperature + difference-bias, as in prev-semester gated cross-attn
        self.tau = nn.Parameter(torch.tensor(float(init_tau)))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        # channel gate on head embeddings conditioned on text
        self.gate_proj = nn.Linear(2 * gate_dim, 1)

    def forward(self, head_embs, attn_maps, text_emb):
        B, N, D = head_embs.shape
        M = text_emb.shape[0]
        q = self.q_proj(text_emb)              # [M, g]
        k = self.k_proj(head_embs)             # [B, N, g]

        # cross-attention scores: text queries the heads
        scores = torch.einsum('mg,bng->bmn', q, k) * self.scale * self.tau  # [B, M, N]

        # difference bias: heads whose embedding is far from the text get suppressed
        qn = F.normalize(q, dim=-1)
        kn = F.normalize(k, dim=-1)
        diff = 1.0 - torch.einsum('mg,bng->bmn', qn, kn)  # cosine distance [B, M, N]
        scores = scores - self.beta * diff

        # sigmoid channel gate conditioned on (text, head) pair
        q_exp = q.unsqueeze(0).unsqueeze(2).expand(B, M, N, -1)
        k_exp = k.unsqueeze(1).expand(B, M, N, -1)
        gate_logits = self.gate_proj(torch.cat([q_exp, k_exp], dim=-1)).squeeze(-1)
        gates = (scores + F.logsigmoid(gate_logits)).softmax(dim=-1)

        prior = torch.einsum('bmn,bnp->bmp', gates, attn_maps)    # [B, M, P]
        return prior, gates


class UWTalk2DINO(nn.Module):
    """DINOv2(frozen) + CLIP-text(frozen) + psi(trainable) + GatedHeadFusion(trainable)."""

    def __init__(self, dino_model='dinov2_vitb14_reg', clip_model='ViT-B/16',
                 dino_dim=768, clip_dim=512, num_heads=12, num_reg=4,
                 talk2dino_weights=None):
        super().__init__()
        import clip as clip_pkg
        self.dino = torch.hub.load('facebookresearch/dinov2', dino_model)
        self.dino.requires_grad_(False).eval()
        self.clip, _ = clip_pkg.load(clip_model, device='cpu', jit=False)
        self.clip.requires_grad_(False).eval()
        self.tokenize = clip_pkg.tokenize

        self.num_heads = num_heads
        self.num_global = 1 + num_reg  # CLS + register tokens
        self.dino_dim = dino_dim

        # psi: CLIP text -> DINO space (same shape as Talk2DINO ProjectionLayer w/ hidden layer)
        self.psi_in = nn.Linear(clip_dim, dino_dim)
        self.psi_hidden = nn.Linear(dino_dim, dino_dim)
        if talk2dino_weights and os.path.exists(talk2dino_weights):
            sd = torch.load(talk2dino_weights, map_location='cpu')
            # Talk2DINO keys: linear_layer.{weight,bias}, hidden_layers.0.* or linear_layer2.*
            self.psi_in.weight.data = sd['linear_layer.weight']
            self.psi_in.bias.data = sd['linear_layer.bias']
            hw = sd.get('hidden_layers.0.weight', sd.get('linear_layer2.weight'))
            hb = sd.get('hidden_layers.0.bias', sd.get('linear_layer2.bias'))
            if hw is not None:
                self.psi_hidden.weight.data = hw
                self.psi_hidden.bias.data = hb
            print(f"psi initialized from {talk2dino_weights}")

        self.fusion = GatedHeadFusion(dim=dino_dim, num_heads=num_heads)
        # learnable mixing of similarity map and attention prior + output temperature
        self.lam_logit = nn.Parameter(torch.tensor(1.5))   # sigmoid -> ~0.82 like paper's 5/6
        self.out_w = nn.Parameter(torch.tensor(10.0))
        self.out_b = nn.Parameter(torch.tensor(0.0))

        self._attn = {}
        self.dino.blocks[-1].attn.qkv.register_forward_hook(self._qkv_hook)

    def _qkv_hook(self, module, inp, out):
        self._attn['qkv'] = out

    def psi(self, t):
        return self.psi_hidden(torch.tanh(self.psi_in(t.float())))

    @torch.no_grad()
    def encode_text(self, classnames, templates=("a photo of a {}.",), device='cuda'):
        embs = []
        for name in classnames:
            toks = self.tokenize([t.format(name) for t in templates]).to(device)
            e = self.clip.encode_text(toks).float().mean(dim=0)
            embs.append(e)
        return torch.stack(embs)  # [M, clip_dim]

    def _attention_maps(self, num_tokens):
        """Recompute CLS->patch per-head attention from cached qkv."""
        qkv = self._attn['qkv']  # [B, T, 3*D]
        B, T, _ = qkv.shape
        H = self.num_heads
        hd = self.dino_dim // H
        qkv = qkv.reshape(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)  # [3, B, H, T, hd]
        q, k = qkv[0], qkv[1]
        cls_q = q[:, :, 0:1]                                       # [B, H, 1, hd]
        attn = (cls_q @ k.transpose(-2, -1)) * (hd ** -0.5)        # [B, H, 1, T]
        attn = attn[:, :, 0, self.num_global:].softmax(dim=-1)
        return attn

    def forward_features(self, images):
        """images: [B, 3, H, W] normalized. Returns patches [B,P,D], attn [B,N,P]."""
        with torch.no_grad():
            out = self.dino.forward_features(images)
            patches = out['x_norm_patchtokens']       # [B, P, D]
            attn = self._attention_maps(patches.shape[1] + self.num_global)
        return patches, attn

    def similarity_maps(self, images, text_emb_clip):
        """Returns per-class logit maps [B, M, h, w] (h=w=sqrt(P))."""
        patches, attn = self.forward_features(images)
        B, P, D = patches.shape
        h = w = int(math.sqrt(P))

        t = self.psi(text_emb_clip)                    # [M, D]
        t_n = F.normalize(t, dim=-1)
        v_n = F.normalize(patches, dim=-1)
        sim = torch.einsum('bpd,md->bmp', v_n, t_n)    # [B, M, P] cosine

        # head-pooled embeddings with softmaxed maps (as Talk2DINO training)
        head_embs = torch.einsum('bnp,bpd->bnd', attn, patches)

        prior, gates = self.fusion(head_embs, attn, text_emb=t)  # [B, M, P]
        # normalize prior to sim range per class
        pr = prior / (prior.amax(dim=-1, keepdim=True) + 1e-6)

        lam = torch.sigmoid(self.lam_logit)
        fused = lam * sim + (1 - lam) * pr             # [B, M, P]
        logits = fused * self.out_w + self.out_b
        return logits.reshape(B, -1, h, w), gates

    def trainable_parameters(self):
        mods = [self.psi_in, self.psi_hidden, self.fusion]
        params = [p for m in mods for p in m.parameters()]
        params += [self.lam_logit, self.out_w, self.out_b]
        return params
