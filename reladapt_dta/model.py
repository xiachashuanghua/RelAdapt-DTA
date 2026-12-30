"""RelAdapt-DTA: Frozen-backbone parameter-efficient cross-target DTA adaptation."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RelationalBackboneDTA(nn.Module):
    """Inductive bipartite neighborhood encoder, feature-only MoE relation induction,
    relation-direction modulation, and isotropic distance affinity readout."""

    def __init__(
        self,
        drug_dim: int = 1024,
        protein_dim: int = 1024,
        dim: int = 100,
        experts: int = 8,
        top_k: int = 5,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.top_k = top_k
        self.drug_encoder = nn.Linear(drug_dim, dim)
        self.protein_encoder = nn.Linear(protein_dim, dim)
        self.edge = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.edge, std=0.02)
        self.neighbor = nn.Linear(2 * dim, dim, bias=False)
        self.attention = nn.Linear(dim, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, 64),
            nn.ReLU(),
            nn.Linear(64, experts),
        )
        # Batched expert weights implement independent two-layer MLPs.
        self.w1 = nn.Parameter(torch.empty(experts, 2 * dim, 64))
        self.b1 = nn.Parameter(torch.zeros(experts, 64))
        self.w2 = nn.Parameter(torch.empty(experts, 64, dim))
        self.b2 = nn.Parameter(torch.zeros(experts, dim))
        for w in (self.w1, self.w2):
            nn.init.normal_(w, std=1.0 / math.sqrt(w.shape[1]))
        self.affinity_bias = nn.Parameter(torch.tensor(0.5))
        self.affinity_scale = nn.Parameter(torch.tensor(0.0))

    def aggregate(
        self,
        base: Tensor,
        neighbors: Tensor,
        mask: Tensor,
        direction: int,
    ) -> Tensor:
        """Direction-aware attention-weighted bipartite neighborhood aggregation (Eq. 1)."""
        edge = self.edge[direction].expand_as(neighbors)
        c = F.relu(self.neighbor(torch.cat([edge, neighbors], dim=-1)))
        weighted = c * torch.sigmoid(self.attention(c)) * mask.unsqueeze(-1)
        return base + weighted.sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)

    def encode(
        self,
        drug_features: Tensor,
        protein_features: Tensor,
        neighbor_ids: Tensor,
        target_ids: Tensor,
        drug_ids: Tensor,
        support_count: int,
    ) -> Tuple[Tensor, Tensor]:
        """Encode target (head) and compound (tail) representations with query-edge masking."""
        protein = self.protein_encoder(protein_features)
        drug = self.drug_encoder(drug_features[drug_ids])
        # Target aggregates exclusively over its K support compounds.
        head = self.aggregate(
            protein[target_ids],
            drug[:, :support_count],
            torch.ones_like(drug_ids[:, :support_count], dtype=torch.bool),
            direction=0,
        )
        # Drugs aggregate only over historical training-target neighbors, masking the current target.
        ids = neighbor_ids[drug_ids]
        mask = (ids >= 0) & (ids != target_ids[:, None, None])
        tail = self.aggregate(drug, protein[ids.clamp_min(0)], mask, direction=1)
        return head[:, None].expand_as(tail), tail

    def relation(self, head: Tensor, tail: Tensor) -> Tensor:
        """Feature-only sparse MoE gating (top-k experts over all-expert softmax)."""
        x = torch.cat([head, tail], dim=-1)
        probabilities = self.gate(x).softmax(-1)
        weights, ids = probabilities.topk(self.top_k, dim=-1)
        hidden = F.relu(torch.einsum("bki,bknij->bknj", x, self.w1[ids]) + self.b1[ids])
        output = torch.einsum("bkni,bknij->bknj", hidden, self.w2[ids]) + self.b2[ids]
        return (output * weights.unsqueeze(-1)).sum(-2).mean(1) / self.top_k

    @staticmethod
    def project(
        head: Tensor,
        tail: Tensor,
        relation: Tensor,
        projections: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Additive modulation along the induced task relation direction (Eq. 3)."""
        offsets = (projections * relation[:, None]).sum(-1, keepdim=True) * relation[:, None]
        return head + offsets[:, 0:1], relation[:, None] + offsets[:, 1:2], tail + offsets[:, 2:3]

    def predict(
        self,
        head: Tensor,
        tail: Tensor,
        relation: Tensor,
        projections: Tensor,
    ) -> Tensor:
        """Isotropic geometric distance readout on standardized affinity scale."""
        h, r, t = self.project(head, tail, relation, projections)
        distance = (h + r - t).norm(dim=-1) / math.sqrt(self.dim)
        return self.affinity_bias - F.softplus(self.affinity_scale) * distance


class RelAdaptDTA(RelationalBackboneDTA):
    """RelAdapt-DTA: Frozen ProtT5 + inductive bipartite aggregation + feature-only MoE
    + continuous label context + width-4 drug bottleneck adapter + signed pair residual head.

    Total trainable meta-parameters: 414,331.
    Test-time target-specific adapted parameters: 1,304
        (100 task relation + 300 modulation vectors + 904 width-4 drug bottleneck adapter).
    """

    def __init__(
        self,
        drug_dim: int = 1024,
        protein_dim: int = 1024,
        dim: int = 100,
        experts: int = 8,
        top_k: int = 5,
        adapter_width: int = 4,
    ) -> None:
        super().__init__(
            drug_dim=drug_dim,
            protein_dim=protein_dim,
            dim=dim,
            experts=experts,
            top_k=top_k,
        )
        self.adapter_width = adapter_width
        self.label_encoder = nn.Sequential(
            nn.Linear(2 * self.dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, self.dim),
        )
        self.adapter_down = nn.Linear(self.dim, adapter_width)
        self.adapter_up = nn.Linear(adapter_width, self.dim)
        nn.init.normal_(self.adapter_up.weight, std=0.01)
        nn.init.zeros_(self.adapter_up.bias)

        self.pair_residual = nn.Linear(4 * self.dim, 1)
        nn.init.zeros_(self.pair_residual.weight)
        nn.init.zeros_(self.pair_residual.bias)

    def relation(self, head: Tensor, tail: Tensor) -> Tensor:
        """Fuse feature-only MoE task relation with support-label context branch."""
        relation = super().relation(head, tail)
        x = torch.cat([head, tail, self._support_labels.unsqueeze(-1)], dim=-1)
        return relation + self.label_encoder(x).mean(1)

    def initial_local(self, relation: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Spawn per-target copies of the shared bottleneck adapter initialization."""
        return tuple(
            p.unsqueeze(0).expand(len(relation), *p.shape)
            for p in (
                self.adapter_down.weight,
                self.adapter_down.bias,
                self.adapter_up.weight,
                self.adapter_up.bias,
            )
        )

    def transformed_tail(self, tail: Tensor, *local: Tensor) -> Tensor:
        """Apply width-r nonlinear residual drug bottleneck adapter (Eq. 2)."""
        down, down_bias, up, up_bias = local
        hidden = F.relu(torch.einsum("bqd,brd->bqr", tail, down) + down_bias[:, None])
        delta = torch.einsum("bqr,bdr->bqd", hidden, up) + up_bias[:, None]
        return tail + delta

    def predict(
        self,
        head: Tensor,
        tail: Tensor,
        relation: Tensor,
        projections: Tensor,
        *local: Tensor,
    ) -> Tensor:
        return self.predict_components(head, tail, relation, projections, *local)[0]

    def predict_components(
        self,
        head: Tensor,
        tail: Tensor,
        relation: Tensor,
        projections: Tensor,
        *local: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Compute isotropic distance score + signed protein-drug interaction residual (Eq. 4)."""
        tail_adapted = self.transformed_tail(tail, *local)
        base = RelationalBackboneDTA.predict(self, head, tail_adapted, relation, projections)
        h, r, t = self.project(head, tail_adapted, relation, projections)
        residual = self.pair_residual(
            torch.cat([h, r.expand_as(h), t, h * t], dim=-1)
        ).squeeze(-1)
        return base + residual, residual

    def adapt(
        self,
        head: Tensor,
        tail: Tensor,
        labels: Tensor,
        steps: int = 5,
        lr: float = 0.1,
        training: bool = True,
        generator: Optional[torch.Generator] = None,
        initial_projections: Optional[Tensor] = None,
    ) -> Tuple[Tensor, ...]:
        """Target-specific inner-loop adaptation of 1,304 local scalar parameters."""
        self._support_labels = labels
        try:
            relation = self.relation(head, tail)
        finally:
            del self._support_labels

        if initial_projections is None:
            projections = (
                torch.randn((len(head), 3, self.dim), device=head.device, generator=generator)
                * 0.02
            ).requires_grad_()
        else:
            if initial_projections.shape != (len(head), 3, self.dim):
                raise ValueError(f"Expected projections shape {(len(head), 3, self.dim)}")
            projections = initial_projections.requires_grad_()

        local: Tuple[Tensor, ...] = (relation, projections, *self.initial_local(relation))
        if not training:
            head, tail = head.detach(), tail.detach()
            local = tuple(x.detach().requires_grad_() for x in local)

        for _ in range(steps):
            loss = (self.predict(head, tail, *local) - labels).square().mean(1).sum()
            gradients = torch.autograd.grad(loss, local, create_graph=training)
            norm = (sum(g.flatten(1).square().sum(-1) for g in gradients) + 1e-12).sqrt()
            scale = (5.0 / norm).clamp(max=1.0)
            local = tuple(
                x - lr * g * scale.reshape((-1,) + (1,) * (g.ndim - 1))
                for x, g in zip(local, gradients)
            )
            if not training:
                local = tuple(x.detach().requires_grad_() for x in local)
        return local

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_trainable_params, local_adapted_params_per_target)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        local_adapter = (
            self.adapter_down.weight.numel()
            + self.adapter_down.bias.numel()
            + self.adapter_up.weight.numel()
            + self.adapter_up.bias.numel()
        )
        local_total = self.dim + 3 * self.dim + local_adapter
        return total, local_total
