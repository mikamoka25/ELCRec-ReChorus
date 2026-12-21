
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from types import SimpleNamespace
from torch.utils.data import DataLoader

from helpers.SeqReader import SeqReader
from models.sequential.ELCRecCosine import ELCRecCosine
from models.sequential.ELCRecInfo import ELCRecInfo
from utils.utils import batch_to_gpu


SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available()

device = torch.device("cuda:0")

args = SimpleNamespace(
    path="../data/",
    dataset="Grocery_and_Gourmet_Food",
    sep="\t",
    device=device,
    model_path="",
    buffer=0,
    num_neg=1,
    dropout=0.5,
    test_all=0,
    history_max=50,
    emb_size=64,
    num_layers=1,
    num_heads=2,
    n_clusters=256,
    cluster_alpha=1.0,
    icl_weight=0.1,
    icl_temperature=1.0,
    intent_pooling="mean",
    crop_ratio=0.2,
    mask_ratio=0.7,
    reorder_ratio=0.2,
    balance_weight=0.1,
    balance_temperature=0.1
)

print("=" * 60)
print("INFORMATION MAXIMIZATION INTEGRATION TEST")
print("=" * 60)
print("GPU:", torch.cuda.get_device_name(0))
print("Seed:", SEED)

corpus = SeqReader(args)

model = ELCRecInfo(args, corpus).to(device)

dataset = model.Dataset(model, corpus, "train")
dataset.prepare()
dataset.actions_before_epoch()

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True,
    num_workers=0,
    collate_fn=dataset.collate_batch
)

batch = batch_to_gpu(next(iter(loader)), device)

model.train()
out = model(batch)

K = args.n_clusters


# T01: Real batch forward
info_loss = out["balance_loss"]

assert torch.isfinite(info_loss)
assert -1e-6 <= info_loss.item() <= math.log(K) + 1e-6

print("\n[T01] Real batch forward")
print("Information loss:", info_loss.item())
print("T01: PASS")


# T02: Independent mathematical verification
with torch.no_grad():

    h = torch.cat([
        out["view1_behavior"],
        out["view2_behavior"]
    ], dim=0).double()

    centers = model.cluster.centers.double()

    logits = (
        F.normalize(h, dim=-1)
        @ F.normalize(centers, dim=-1).T
    ) / args.balance_temperature

    probabilities = logits.softmax(dim=-1)
    marginal = probabilities.mean(dim=0)

    marginal_entropy = -(
        marginal * marginal.clamp_min(1e-12).log()
    ).sum()

    conditional_entropy = -(
        probabilities
        * probabilities.clamp_min(1e-12).log()
    ).sum(dim=-1).mean()

    mutual_information = (
        marginal_entropy - conditional_entropy
    )

    reference_loss = math.log(K) - mutual_information

    torch.testing.assert_close(
        info_loss.double(),
        reference_loss,
        atol=1e-5,
        rtol=1e-4
    )

print("\n[T02] Formula consistency")
print("Probability shape:", tuple(probabilities.shape))
print("Marginal entropy:", marginal_entropy.item())
print("Conditional entropy:", conditional_entropy.item())
print("Mutual information:", mutual_information.item())
print("Reference loss:", reference_loss.item())
print("T02: PASS")


# T03: Information-only gradient propagation
encoder_param = model.transformer_block[0].linear2.weight
center_param = model.cluster.centers

encoder_grad, center_grad = torch.autograd.grad(
    info_loss,
    (encoder_param, center_param),
    retain_graph=True
)

assert torch.isfinite(encoder_grad).all()
assert torch.isfinite(center_grad).all()

assert encoder_grad.norm().item() > 0
assert center_grad.norm().item() > 0

print("\n[T03] Information-only gradients")
print("Encoder grad:", encoder_grad.norm().item())
print("Center grad:", center_grad.norm().item())
print("T03: PASS")


# T04: Joint objective
base_loss = ELCRecCosine.loss(model, out)
total_loss = model.loss(out)

expected = (
    base_loss + args.balance_weight * info_loss
)

torch.testing.assert_close(total_loss, expected)
assert torch.isfinite(total_loss)

print("\n[T04] Joint objective")
print("Base loss:", base_loss.item())
print("Weighted information:",
      (args.balance_weight * info_loss).item())
print("Total loss:", total_loss.item())
print("T04: PASS")


# T05: Assignment statistics
with torch.no_grad():

    ids = torch.cat([
        out["view1_intent"],
        out["view2_intent"]
    ])

    expected_ids = logits.argmax(dim=-1)

    agreement = (
        ids == expected_ids
    ).float().mean().item()

    counts = torch.bincount(ids, minlength=K)

    p = counts.float() / len(ids)
    active = p > 0

    hard_entropy = -(
        p[active] * p[active].log()
    ).sum()

    normalized_mi = (
        mutual_information / math.log(K)
    )

    assert -1e-6 <= normalized_mi.item() <= 1 + 1e-6

    assert agreement == 1.0

print("\n[T05] Assignment statistics")
print("Assignment agreement:", agreement)
print("Soft effective clusters:",
      marginal_entropy.exp().item())
print("Mean maximum probability:",
      probabilities.max(dim=-1).values.mean().item())
print("Normalized mutual information:",
      normalized_mi.item())
print("Hard active clusters:",
      int(active.sum().item()))
print("Hard effective clusters:",
      hard_entropy.exp().item())
print("Hard largest cluster share:",
      p.max().item())
print("T05: PASS")


# T06: Joint optimization
optimizer = torch.optim.Adam(
    model.customize_parameters(),
    lr=0.001
)

registered = any(
    param is center_param
    for group in optimizer.param_groups
    for param in group["params"]
)

assert registered

encoder_before = encoder_param.detach().clone()
center_before = center_param.detach().clone()

optimizer.zero_grad()
total_loss.backward()
optimizer.step()

encoder_update = (
    encoder_param.detach() - encoder_before
).norm().item()

center_update = (
    center_param.detach() - center_before
).norm().item()

assert np.isfinite(encoder_update)
assert np.isfinite(center_update)

assert encoder_update > 0
assert center_update > 0

print("\n[T06] Joint optimization")
print("Centers registered:", registered)
print("Encoder update:", encoder_update)
print("Center update:", center_update)
print("T06: PASS")


# T07: Evaluation isolation
model.eval()

with torch.no_grad():

    eval_out = model(batch)

    cosine_out = ELCRecCosine.forward(model, batch)

    assert "balance_loss" not in eval_out
    assert "icl_loss" not in eval_out

    assert torch.isfinite(eval_out["prediction"]).all()

    torch.testing.assert_close(
        eval_out["prediction"],
        cosine_out["prediction"],
        atol=1e-6,
        rtol=1e-5
    )

print("\n[T07] Evaluation isolation")
print("Recommendation scoring unchanged: True")
print("T07: PASS")

print("\n" + "=" * 60)
print("INFORMATION INTEGRATION: ALL 7 TESTS PASSED")
print("=" * 60)
