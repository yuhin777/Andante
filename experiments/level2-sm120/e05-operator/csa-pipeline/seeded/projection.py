"""E1's B1 projection splits as observed in the RTX 5090 Q1024 Nsight traces."""

import torch


def project(x, weight, parts, *, fp32=False):
    # Respect the partial-result type of the archived splitKreduce kernel.
    kwargs = {"out_dtype": torch.float32} if fp32 else {}
    partials = [torch.mm(a, b.T, **kwargs)
                for a, b in zip(x.chunk(parts, 1), weight.chunk(parts, 1), strict=True)]
    return torch.stack(partials).float().sum(0).to(torch.float32 if fp32 else torch.bfloat16)


class SplitPreparation:
    """Only for numerical replay on GPUs whose cuBLAS heuristics choose other splits."""

    def __init__(self, prepared):
        if prepared.batch != 1 or prepared.rows != 1024:
            raise ValueError("The archived split-K schedule is for B1 Q1024")
        self.prepared = prepared

    def __getattr__(self, name):
        return getattr(self.prepared, name)

    def compress(self, width):
        from prep import _pool

        weights, previous, bias = self.compressors[width]
        values = project(self.hidden, weights, 2, fp32=True)
        groups = self.rows // 4
        out = self.hidden.new_empty((1, groups, width))
        _pool[(groups, 1, width // 32)](values, previous, bias, out, groups, width)
        return self._rotate(out, width, 1, groups, self.group_rope, True)

    def run(self):
        latent = torch.nn.functional.rms_norm(self.hidden @ self.q_a.T, (1024,), eps=1e-6)
        q = self._rotate(latent @ self.q_b.T, 512, 64, self.rows, self.rope, True)
        local = self._rotate(project(self.hidden, self.kv, 2), 512, 1, self.rows, self.rope, True)
        index = self._rotate(latent @ self.q_index.T, 128, 64, self.rows, self.rope, False)
        index = index.reshape(-1, 128) @ self.hadamard
        weights = (project(self.hidden, self.head_weights, 8) * (128 * 64) ** -0.5).float()
        return (q.view(self.rows, 1, 64, 512), local.view(1, self.rows, 512),
                self.compress(512), index.view(self.rows, 64, 128),
                self.compress(128) @ self.hadamard, weights)
