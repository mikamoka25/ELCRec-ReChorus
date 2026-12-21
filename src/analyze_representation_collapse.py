
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import pandas as pd

from torch.utils.data import DataLoader

from helpers.SeqReader import SeqReader
from models.sequential.ELCRecFull import ELCRecFull
from utils.utils import batch_to_gpu


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

ROOT = Path(
    r"E:\ML\ELCRec-ReChorus\results"
)

OUTPUT = Path(sys.argv[1])
OUTPUT.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = [
    (
        "Grocery_and_Gourmet_Food",
        "SASRec",
        ROOT /
        "formal_grocery_baselines_20261218_231307" /
        "SASRec" / "model.pt"
    ),
    (
        "Grocery_and_Gourmet_Food",
        "ELCRec",
        ROOT /
        "formal_grocery_elcrec_20261218_230000" /
        "model.pt"
    ),
    (
        "MovieLens_1M",
        "SASRec",
        ROOT /
        "formal_ml1m_20261219_001109" /
        "SASRec" / "model.pt"
    ),
    (
        "MovieLens_1M",
        "ELCRec",
        ROOT /
        "formal_ml1m_20261219_001109" /
        "ELCRecFull" / "model.pt"
    )
]


def representation_statistics(H):

    H = H.cpu().double()

    N, D = H.shape

    assert N > 1
    assert torch.isfinite(H).all()

    # Mean pairwise cosine similarity
    H_unit = F.normalize(H, dim=-1)

    sum_vector = H_unit.sum(dim=0)

    pairwise_cosine = (
        sum_vector.square().sum()
        - H_unit.square().sum()
    ) / (N * (N - 1))

    # Centered variance
    centered = H - H.mean(
        dim=0, keepdim=True
    )

    variance_ratio = (
        centered.square().sum()
        / H.square().sum().clamp(min=1e-12)
    )

    # Covariance eigenvalues
    covariance = (
        centered.T @ centered
    ) / (N - 1)

    eigenvalues = torch.linalg.eigvalsh(
        covariance
    ).clamp(min=0)

    # Participation-ratio effective dimensionality
    effective_dim = (
        eigenvalues.sum().square()
        / eigenvalues.square().sum().clamp(
            min=1e-12
        )
    )

    # Fraction of variance in the largest direction
    top1_variance = (
        eigenvalues.max()
        / eigenvalues.sum().clamp(min=1e-12)
    )

    return {
        "samples": N,
        "embedding_dim": D,
        "mean_behavior_norm":
            H.norm(dim=-1).mean().item(),
        "mean_pairwise_cosine":
            pairwise_cosine.item(),
        "centered_variance_ratio":
            variance_ratio.item(),
        "effective_dimension":
            effective_dim.item(),
        "top1_variance_share":
            top1_variance.item()
    }


@torch.no_grad()
def analyze(dataset_name, model_name, checkpoint):

    print("\n" + "=" * 60)
    print("Dataset:", dataset_name)
    print("Model:", model_name)
    print("Checkpoint:", checkpoint)

    assert checkpoint.is_file()

    args = SimpleNamespace(
        path="../data/",
        dataset=dataset_name,
        sep="\t",
        device=DEVICE,
        model_path=str(checkpoint),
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
        reorder_ratio=0.2
    )

    corpus = SeqReader(args)

    model = ELCRecFull(args, corpus).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    # Both models share the same SASRec encoder.
    # For SASRec, ELCM and mask parameters are unused.
    if model_name == "SASRec":

        incompatible = model.load_state_dict(
            state, strict=False
        )

        expected_missing = {
            "cluster.centers",
            "mask_embedding"
        }

        assert set(
            incompatible.missing_keys
        ) == expected_missing

        assert not incompatible.unexpected_keys

    else:

        model.load_state_dict(
            state, strict=True
        )

    model.eval()

    dataset = model.Dataset(
        model, corpus, "dev"
    )

    dataset.prepare()

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_batch
    )

    behaviors = []

    for batch in loader:

        batch = batch_to_gpu(batch, DEVICE)

        hidden = model.encode_history(
            batch["history_items"],
            batch["lengths"]
        )

        h = model.pool_behavior(
            hidden,
            batch["lengths"]
        )

        behaviors.append(h.cpu())

    H = torch.cat(behaviors, dim=0)

    result = representation_statistics(H)

    result["dataset"] = dataset_name
    result["model"] = model_name
    result["split"] = "dev"
    result["checkpoint"] = str(checkpoint)

    print(json.dumps(result, indent=2))

    return result


results = []

for dataset_name, model_name, checkpoint in EXPERIMENTS:

    result = analyze(
        dataset_name,
        model_name,
        checkpoint
    )

    results.append(result)


pd.DataFrame(results).to_csv(
    OUTPUT / "representation_comparison.csv",
    index=False
)

with open(
    OUTPUT / "representation_comparison.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 60)
print("REPRESENTATION ANALYSIS: PASS")
print("Results:", OUTPUT)
print("=" * 60)
