
import random
import numpy as np
import torch

from types import SimpleNamespace
from torch.utils.data import DataLoader

from helpers.SeqReader import SeqReader
from models.sequential.SASRec import SASRec
from models.sequential.ELCRecFull import ELCRecFull
from utils.utils import batch_to_gpu


# 1. Reproducibility
SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available()

device = torch.device("cuda:0")

print("=" * 60)
print("FULL ELCREC REAL BATCH TEST")
print("=" * 60)
print("GPU:", torch.cuda.get_device_name(0))
print("Seed:", SEED)


# 2. Configuration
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
    crop_ratio=0.2,
    mask_ratio=0.7,
    reorder_ratio=0.2
)


# 3. Real ReChorus dataset
corpus = SeqReader(args)
model = ELCRecFull(args, corpus).to(device)

dataset = model.Dataset(model, corpus, "train")
dataset.prepare()
dataset.actions_before_epoch()

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0,
    collate_fn=dataset.collate_batch
)

batch = batch_to_gpu(
    next(iter(loader)),
    device
)

B = batch["history_items"].shape[0]

assert B == 16


# T01. Verify augmentation
print("\n[T01] Data augmentation")

for view in ("view1", "view2"):

    augmented = batch[view]
    lengths = batch[view + "_length"]

    assert (lengths > 0).all()

    assert (lengths <= batch["lengths"]).all()

    assert (augmented >= 0).all()

    assert (augmented <= model.mask_token).all()

    n_masks = 0
    n_crops = 0

    for i in range(B):

        n = int(batch["lengths"][i].item())
        m = int(lengths[i].item())

        original = batch["history_items"][i, :n]
        current = augmented[i, :m]

        assert (current > 0).all()

        # Padding must remain zero
        assert (augmented[i, m:] == 0).all()

        masked = current == model.mask_token

        n_masks += int(masked.sum().item())

        if m < n:
            n_crops += 1

            # Cropped view must be contiguous
            assert any(
                torch.equal(
                    current,
                    original[j:j + m]
                )
                for j in range(n - m + 1)
            )

        elif masked.any():

            # Unmasked positions must remain unchanged
            assert torch.equal(
                current[~masked],
                original[~masked]
            )

        else:

            # Reordering preserves the item multiset
            assert torch.equal(
                current.sort().values,
                original.sort().values
            )

    print(view, "shape:", tuple(augmented.shape))
    print(view, "lengths:", lengths.tolist())
    print(view, "masked positions:", n_masks)
    print(view, "cropped sequences:", n_crops)

print("T01: PASS")


# T02. Forward pass
model.train()

out = model(batch)

h1 = out["view1_behavior"]
h2 = out["view2_behavior"]

centers = model.cluster.centers

print("\n[T02] Behavior representations")
print("View 1:", tuple(h1.shape))
print("View 2:", tuple(h2.shape))

assert h1.shape == (B, 3200)
assert h2.shape == (B, 3200)
assert torch.isfinite(h1).all()
assert torch.isfinite(h2).all()

print("T02: PASS")


# T03. Independently verify nearest centers
print("\n[T03] Nearest intent assignment")

with torch.no_grad():

    for name, h in [
        ("view1", h1),
        ("view2", h2)
    ]:

        reference_ids = torch.stack([
            (centers - row).square().sum(-1).argmin()
            for row in h
        ])

        actual_ids = out[name + "_intent"]

        assert torch.equal(
            reference_ids, actual_ids
        )

        print(name, "IDs:", actual_ids.tolist())

print("T03: PASS")


# T04. Verify contrastive loss formulas
seq_loss = out["seq_loss"]
intent_loss = out["intent_loss"]
icl_loss = out["icl_loss"]

with torch.no_grad():

    ids1 = out["view1_intent"]
    ids2 = out["view2_intent"]

    z1 = h1 + centers[ids1]
    z2 = h2 + centers[ids2]

    z = torch.cat([z1, z2], dim=0)

    # Independent log-sum-exp reference
    seq_reference = []

    for i in range(2 * B):

        scores = (
            z @ z[i]
        ) / model.temperature

        positive = scores[(i + B) % (2 * B)]

        valid = (
            torch.arange(2 * B, device=device) != i
        )

        seq_reference.append(
            torch.logsumexp(scores[valid], dim=0)
            - positive
        )

    seq_reference = torch.stack(
        seq_reference
    ).sum() / B

    h = torch.cat([h1, h2], dim=0)
    ids = torch.cat([ids1, ids2], dim=0)

    intent_reference = []

    for i in range(2 * B):

        scores = (
            centers @ h[i]
        ) / model.temperature

        intent_reference.append(
            torch.logsumexp(scores, dim=0)
            - scores[ids[i]]
        )

    intent_reference = torch.stack(
        intent_reference
    ).sum() / B

    torch.testing.assert_close(
        seq_loss, seq_reference,
        atol=1e-3, rtol=1e-4
    )

    torch.testing.assert_close(
        intent_loss, intent_reference,
        atol=1e-3, rtol=1e-4
    )

torch.testing.assert_close(
    icl_loss,
    seq_loss + intent_loss
)

assert torch.isfinite(icl_loss)

print("\n[T04] Contrastive losses")
print("Sequence loss:", seq_loss.item())
print("Intent loss:", intent_loss.item())
print("ICL loss:", icl_loss.item())
print("T04: PASS")


# T05. Full objective
rec_loss = SASRec.loss(model, out)
cluster_loss = out["cluster_loss"]

total_loss = model.loss(out)

reference_loss = (
    rec_loss
    + args.cluster_alpha * cluster_loss
    + args.icl_weight * icl_loss
)

torch.testing.assert_close(
    total_loss, reference_loss
)

assert torch.isfinite(total_loss)

print("\n[T05] Full objective")
print("Recommendation loss:", rec_loss.item())
print("Cluster loss:", cluster_loss.item())
print("Weighted ICL:", (0.1 * icl_loss).item())
print("Total loss:", total_loss.item())
print("T05: PASS")


# T06. Gradients from ICL alone
encoder_param = model.transformer_block[0].linear2.weight

encoder_grad, center_grad = torch.autograd.grad(
    icl_loss,
    (encoder_param, centers),
    retain_graph=True
)

assert torch.isfinite(encoder_grad).all()
assert torch.isfinite(center_grad).all()

assert encoder_grad.norm().item() > 0
assert center_grad.norm().item() > 0

print("\n[T06] ICL-only gradients")
print("Encoder grad:", encoder_grad.norm().item())
print("Center grad:", center_grad.norm().item())
print("T06: PASS")


# T07. Full model optimization
optimizer = torch.optim.Adam(
    model.customize_parameters(),
    lr=0.001
)

encoder_before = encoder_param.detach().clone()
centers_before = centers.detach().clone()

optimizer.zero_grad()
total_loss.backward()
optimizer.step()

encoder_update = (
    encoder_param.detach() - encoder_before
).norm().item()

center_update = (
    centers.detach() - centers_before
).norm().item()

assert np.isfinite(encoder_update)
assert np.isfinite(center_update)
assert encoder_update > 0
assert center_update > 0

print("\n[T07] Joint optimization")
print("Encoder update:", encoder_update)
print("Center update:", center_update)
print("T07: PASS")


# T08. Evaluation isolation
model.eval()

with torch.no_grad():

    baseline = SASRec.forward(
        model, batch
    )["prediction"]

    eval_out = model(batch)

    torch.testing.assert_close(
        baseline,
        eval_out["prediction"],
        atol=1e-6,
        rtol=1e-5
    )

    assert "icl_loss" not in eval_out
    assert "cluster_loss" not in eval_out

print("\n[T08] Evaluation isolation")
print("Recommendation scoring unchanged: True")
print("T08: PASS")

print("\n" + "=" * 60)
print("FINAL RESULT: ALL 8 TESTS PASSED")
print("=" * 60)
