import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dims=(512, 256, 128),
        latent_dim: int = 32,
        num_levels: int = 3,
        codebook_size: int = 256,
        beta: float = 0.25,
        usage_weight: float = 0.0,
        recon_weight: float = 1.0,
        rq_mean: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.beta = beta
        self.usage_weight = usage_weight
        self.recon_weight = recon_weight
        self.rq_mean = rq_mean

        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.01) for _ in range(num_levels)]
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def quantize(self, z):
        residual = z
        quantized = torch.zeros_like(z)
        codes = []
        q_loss = z.new_zeros(())
        usage_loss = z.new_zeros(())
        for codebook in self.codebooks:
            dist = torch.cdist(residual, codebook)
            idx = dist.argmin(dim=1)
            e = codebook[idx]
            quantized = quantized + e
            codes.append(idx)
            if self.rq_mean:
                codebook_loss = F.mse_loss(e, residual.detach())
                commit_loss = F.mse_loss(residual, e.detach())
            else:
                codebook_loss = ((residual.detach() - e) ** 2).sum(dim=1).mean()
                commit_loss = ((residual - e.detach()) ** 2).sum(dim=1).mean()
            q_loss = q_loss + codebook_loss + self.beta * commit_loss
            if self.usage_weight:
                prob = torch.softmax(-dist, dim=1).mean(dim=0)
                usage_loss = usage_loss - (prob * torch.log(prob + 1e-8)).sum()
            residual = residual - e
        return quantized, codes, q_loss, usage_loss

    def forward(self, x):
        z = self.encode(x)
        zq, codes, q_loss, usage_loss = self.quantize(z)
        zq_st = z + (zq - z).detach()
        x_hat = self.decode(zq_st)
        recon = F.mse_loss(x_hat, x)
        loss = self.recon_weight * recon + q_loss - self.usage_weight * usage_loss
        return {
            "loss": loss,
            "recon": recon,
            "q_loss": q_loss,
            "usage_loss": usage_loss,
            "x_hat": x_hat,
            "codes": codes,
            "z": z,
        }

    @torch.no_grad()
    def encode_codes(self, x, batch_size: int = 4096):
        self.eval()
        all_codes = []
        for start in range(0, len(x), batch_size):
            z = self.encode(x[start : start + batch_size])
            residual = z
            level_codes = []
            for codebook in self.codebooks:
                dist = torch.cdist(residual, codebook)
                idx = dist.argmin(dim=1)
                residual = residual - codebook[idx]
                level_codes.append(idx)
            all_codes.append(torch.stack(level_codes, dim=1).cpu())
        return torch.cat(all_codes, dim=0).numpy()

    @torch.no_grad()
    def reset_dead_codes(self, x, seed: int = 0) -> list[int]:
        """Move unused codes at each level onto random current residuals."""
        gen = torch.Generator().manual_seed(seed)
        residual = self.encode(x)
        n_reset = []
        for codebook in self.codebooks:
            idx = torch.cdist(residual, codebook).argmin(dim=1)
            dead = (torch.bincount(idx, minlength=codebook.shape[0]) == 0).nonzero().squeeze(1)
            if len(dead):
                pick = torch.randperm(len(residual), generator=gen)[: len(dead)].to(residual.device)
                codebook.data[dead] = residual[pick].to(codebook.dtype)
                idx = torch.cdist(residual, codebook).argmin(dim=1)
            residual = residual - codebook[idx]
            n_reset.append(int(len(dead)))
        return n_reset


@torch.no_grad()
def init_codebooks_kmeans(model: RQVAE, x: torch.Tensor, seed: int = 0) -> None:
    from sklearn.cluster import KMeans

    z = model.encode(x)
    residual = z
    for codebook in model.codebooks:
        data = residual.detach().cpu().numpy()
        k = codebook.shape[0]
        if len(data) >= k:
            km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(data)
            centers = km.cluster_centers_
        else:
            centers = np.random.RandomState(seed).normal(size=(k, data.shape[1])).astype(np.float32)
        codebook.copy_(torch.tensor(centers, dtype=codebook.dtype, device=codebook.device))
        dist = torch.cdist(residual, codebook)
        idx = dist.argmin(dim=1)
        residual = residual - codebook[idx]


@torch.no_grad()
def codebook_usage(model: RQVAE, codes: np.ndarray) -> list[float]:
    usage = []
    for level in range(codes.shape[1]):
        usage.append(len(np.unique(codes[:, level])) / model.codebook_size)
    return usage


def build_semantic_ids(
    codes: np.ndarray,
    num_items: int,
    codebook_size: int = 256,
) -> tuple[np.ndarray, dict]:
    """Append a collision token so every item gets a unique 4-token id."""
    assert codes.shape[0] == num_items, (codes.shape[0], num_items)
    sid = np.zeros((num_items + 1, codes.shape[1] + 1), dtype=np.int64)
    sid[1:, : codes.shape[1]] = codes

    groups: dict[tuple, list[int]] = {}
    for item_id in range(1, num_items + 1):
        key = tuple(codes[item_id - 1].tolist())
        groups.setdefault(key, []).append(item_id)

    max_group = 0
    overflow = 0
    for _, items in groups.items():
        items.sort()
        max_group = max(max_group, len(items))
        for rank, item_id in enumerate(items):
            if rank >= codebook_size:
                overflow += 1
                sid[item_id, -1] = rank % codebook_size
            else:
                sid[item_id, -1] = rank

    stats = {
        "num_items": num_items,
        "num_prefix_groups": len(groups),
        "max_collision_group": max_group,
        "collision_overflow": overflow,
        "unique_sids": len({tuple(row) for row in sid[1:].tolist()}),
    }
    return sid, stats
