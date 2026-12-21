"""ELCRec A-side module, paper v5 equations (3) and (5).
Register once in the parent model before creating the optimizer:
    self.cluster = IntentCluster(hidden_size, n_clusters)
For pooled sequences h [batch, hidden_size], call self.cluster(h) once
for equation (3). For each augmented view call self.cluster.assign(view).
The parent model combines losses according to equation (8).
Run this file directly for a CPU smoke test with PyTorch.
"""
import torch
from torch import nn
from torch.nn import functional as F


class IntentCluster(nn.Module):
    def __init__(self, hidden_size, n_clusters):
        super().__init__()
        if n_clusters < 2 or hidden_size < 1:
            raise ValueError("Expected at least two clusters and a positive hidden size")
        self.centers = nn.Parameter(torch.empty(n_clusters, hidden_size))
        nn.init.xavier_uniform_(self.centers)

    def forward(self, h):
        """Equation (3), align each sequence with all centers."""
        h_unit = F.normalize(h, dim=-1)
        c_unit = F.normalize(self.centers, dim=-1)
        separation = torch.pdist(c_unit).square().mean()
        alignment = torch.cdist(h_unit, c_unit).square().mean()
        return alignment - separation

    def assign(self, view):
        """Equation (5), query in the original embedding space."""
        with torch.no_grad():
            ids = torch.cdist(view, self.centers).argmin(dim=1)
        return ids, self.centers[ids]


def smoke_test():
    torch.manual_seed(7)
    model = IntentCluster(hidden_size=4, n_clusters=3).double()
    h = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    loss = model(h)
    hu, cu = F.normalize(h, dim=-1), F.normalize(model.centers, dim=-1)
    alignment = (hu[:, None] - cu[None, :]).square().sum(-1).mean()
    distances = (cu[:, None] - cu[None, :]).square().sum(-1)
    reference = alignment - distances.sum() / 6
    torch.testing.assert_close(loss, reference)
    ids, selected = model.assign(h)
    expected = (h[:, None] - model.centers[None, :]).square().sum(-1).argmin(1)
    torch.testing.assert_close(ids, expected)
    torch.testing.assert_close(selected, model.centers[expected])
    before = model.centers.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss.backward()
    for grad in (h.grad, model.centers.grad):
        assert torch.isfinite(grad).all() and grad.norm() > 0
    optimizer.step()
    change = (model.centers.detach() - before).norm().item()
    assert change > 0
    print(f"PASS | loss={loss.item():.6f} | center update={change:.6f}")


if __name__ == "__main__":
    smoke_test()
