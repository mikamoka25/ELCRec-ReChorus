
import random
import numpy as np
import torch

from types import SimpleNamespace
from torch.utils.data import DataLoader

from helpers.SeqReader import SeqReader
from models.sequential.SASRec import SASRec
from models.sequential.ELCRec import ELCRec
from utils.utils import batch_to_gpu


# 1. Reproducibility
SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "CUDA unavailable"

device = torch.device("cuda:0")

print("=" * 60)
print("ELCM REAL BATCH INTEGRATION TEST")
print("=" * 60)
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Seed:", SEED)


# 2. Experiment configuration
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
    cluster_alpha=1.0
)


# 3. Read the real ReChorus dataset
corpus = SeqReader(args)

print("\nDataset:", args.dataset)
print("Users:", corpus.n_users - 1)
print("Items:", corpus.n_items - 1)


# 4. Initialize the model and optimizer
model = ELCRec(args, corpus).to(device)

optimizer = torch.optim.Adam(
    model.customize_parameters(),
    lr=0.001
)


# 5. Obtain a real training batch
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

batch = next(iter(loader))
batch = batch_to_gpu(batch, device)

B = batch["history_items"].shape[0]

print("\n[T01] Real batch")
print("History shape:", tuple(batch["history_items"].shape))
print("Candidate shape:", tuple(batch["item_id"].shape))
print("Lengths:", batch["lengths"].tolist())

assert B == 16
assert (batch["lengths"] > 0).all()

print("T01: PASS")


# 6. Check recommendation scoring equivalence
model.eval()

with torch.no_grad():

    baseline_prediction = SASRec.forward(
        model, batch
    )["prediction"]

    elcm_prediction = model(batch)["prediction"]

torch.testing.assert_close(
    baseline_prediction,
    elcm_prediction,
    atol=1e-6,
    rtol=1e-5
)

print("\n[T02] SASRec scoring equivalence")
print(
    "Max difference:",
    (baseline_prediction - elcm_prediction).abs().max().item()
)

print("T02: PASS")


# 7. Check training forward pass
model.train()

out = model(batch)

behavior = out["behavior"]
centers = model.cluster.centers

print("\n[T03] Representation shapes")
print("Prediction:", tuple(out["prediction"].shape))
print("Behavior:", tuple(behavior.shape))
print("Centers:", tuple(centers.shape))

assert behavior.shape == (B, 3200)
assert centers.shape == (256, 3200)

assert torch.isfinite(behavior).all()
assert torch.isfinite(centers).all()

print("T03: PASS")


# 8. Check optimizer registration
registered = any(
    p is centers
    for group in optimizer.param_groups
    for p in group["params"]
)

assert registered

print("\n[T04] Optimizer registration")
print("Centers registered:", registered)
print("T04: PASS")


# 9. Verify joint loss
rec_loss = SASRec.loss(model, out)
cluster_loss = out["cluster_loss"]

total_loss = model.loss(out)

reference_loss = (
    rec_loss + args.cluster_alpha * cluster_loss
)

torch.testing.assert_close(total_loss, reference_loss)

assert torch.isfinite(rec_loss)
assert torch.isfinite(cluster_loss)
assert torch.isfinite(total_loss)

print("\n[T05] Loss calculation")
print("Recommendation loss:", rec_loss.item())
print("Cluster loss:", cluster_loss.item())
print("Total loss:", total_loss.item())
print("T05: PASS")


# 10. Verify gradients from cluster loss alone
encoder_param = model.transformer_block[0].linear2.weight

encoder_grad, center_grad = torch.autograd.grad(
    cluster_loss,
    (encoder_param, centers),
    retain_graph=True
)

assert torch.isfinite(encoder_grad).all()
assert torch.isfinite(center_grad).all()

assert encoder_grad.norm().item() > 0
assert center_grad.norm().item() > 0

print("\n[T06] Cluster-only gradients")
print("Transformer grad:", encoder_grad.norm().item())
print("Center grad:", center_grad.norm().item())
print("T06: PASS")


# 11. Perform one joint optimization step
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


print("\n" + "=" * 60)
print("FINAL RESULT: ALL 7 TESTS PASSED")
print("=" * 60)
