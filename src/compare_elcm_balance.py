import numpy as np

from torch.nn.utils.rnn import pad_sequence

import json
import sys
import math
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
        "raw_mean",
        "Grocery_and_Gourmet_Food",
        ROOT /
        "grocery_mean_pooling10_20261218_222917" /
        "model.pt"
    ),
    (
        "cosine_mean",
        "Grocery_and_Gourmet_Food",
        ROOT /
        "exploratory_cosine_grocery10_20261219_114031" /
        "model.pt"
    ),
    (
        "balanced_mean",
        "Grocery_and_Gourmet_Food",
        ROOT /
        "exploratory_balanced_grocery10_20261219_144944" /
        "model.pt"
    )
]


@torch.no_grad()

def assignment_statistics(ids, K):

    counts = torch.bincount(
        ids, minlength=K
    )

    p = counts.float() / len(ids)
    active = p > 0

    entropy = -(
        p[active] * p[active].log()
    ).sum().item()

    return {
        "samples": len(ids),
        "active_clusters": int(active.sum().item()),
        "largest_cluster_share": p.max().item(),
        "largest_cluster_id": int(counts.argmax().item()),
        "normalized_entropy": entropy / math.log(K),
        "effective_clusters": math.exp(entropy)
    }


def compare_distances(H, C):

    K = C.shape[0]

    # Original Euclidean assignment
    raw_ids = torch.cdist(
        H, C
    ).argmin(dim=1)

    # Normalized Euclidean / cosine assignment
    H_unit = F.normalize(H, dim=-1)
    C_unit = F.normalize(C, dim=-1)

    cosine_ids = (
        H_unit @ C_unit.T
    ).argmax(dim=1)

    # Average pairwise cosine similarity of behaviors
    n = H_unit.shape[0]

    sum_vector = H_unit.sum(dim=0)

    pairwise_cosine = (
        sum_vector.square().sum()
        - H_unit.square().sum()
    ) / (n * (n - 1))

    winner = torch.bincount(
        raw_ids, minlength=K
    ).argmax()

    return {
        "raw_euclidean":
            assignment_statistics(raw_ids, K),

        "cosine":
            assignment_statistics(cosine_ids, K),

        "assignment_agreement":
            (raw_ids == cosine_ids).float().mean().item(),

        "mean_behavior_norm":
            H.norm(dim=-1).mean().item(),

        "mean_behavior_pairwise_cosine":
            pairwise_cosine.item(),

        "raw_winner_center_norm":
            C[winner].norm().item()
    }

def soft_assignment_statistics(H, C, temperature=0.1):

    H_unit = F.normalize(H.double(), dim=-1)
    C_unit = F.normalize(C.double(), dim=-1)

    logits = (
        H_unit @ C_unit.T
    ) / temperature

    probabilities = logits.softmax(dim=-1)

    marginal = probabilities.mean(dim=0)

    marginal_entropy = -(
        marginal
        * marginal.clamp_min(1e-12).log()
    ).sum()

    conditional_entropy = -(
        probabilities
        * probabilities.clamp_min(1e-12).log()
    ).sum(dim=1).mean()

    mutual_information = (
        marginal_entropy - conditional_entropy
    )

    K = C.shape[0]

    return {
        "temperature": temperature,

        "soft_effective_clusters":
            marginal_entropy.exp().item(),

        "soft_largest_cluster_share":
            marginal.max().item(),

        "marginal_entropy":
            marginal_entropy.item(),

        "conditional_entropy":
            conditional_entropy.item(),

        "normalized_mutual_information":
            mutual_information.item() / math.log(K),

        "mutual_information":
            mutual_information.item(),

        "mean_max_probability":
            probabilities.max(dim=1).values.mean().item(),

        "balance_loss":
            math.log(K) - marginal_entropy.item()
    }

def analyze(dataset_name, checkpoint, variant):

    print("\n" + "=" * 60)
    print("Dataset:", dataset_name)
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

    # Load data and trained model
    corpus = SeqReader(args)

    model = ELCRecFull(args, corpus).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state, strict=True)
    model.eval()

    # Validation set only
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
    augmented_behaviors = []

    np.random.seed(1)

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

        behaviors.append(h)

        # Generate one augmented view for every dev sample
        sequences = batch["history_items"].cpu().numpy()
        lengths = batch["lengths"].cpu().numpy()

        views = []

        for seq, length in zip(sequences, lengths):

            original = seq[:int(length)]

            aug = dataset.augment(original)

            views.append(
                torch.from_numpy(aug)
            )

        view_lengths = torch.tensor(
            [len(v) for v in views],
            dtype=torch.long,
            device=DEVICE
        )

        view_history = pad_sequence(
            views,
            batch_first=True,
            padding_value=0
        ).to(DEVICE)

        h_aug = model.encode_augmented(
            view_history,
            view_lengths
        )

        augmented_behaviors.append(h_aug)

    H = torch.cat(behaviors, dim=0)
    C = model.cluster.centers

    N, D = H.shape
    K = C.shape[0]

    assert D == 64
    assert K == 256
    assert torch.isfinite(H).all()
    assert torch.isfinite(C).all()

    # Nearest-center assignment
    ids, selected = model.cluster.assign(H)

    counts = torch.bincount(
        ids, minlength=K
    )

    p = counts.float() / N

    active = p > 0

    entropy = -(
        p[active] * p[active].log()
    ).sum().item()

    # Raw embedding space
    distances = torch.cdist(H, C)

    nearest_two = distances.topk(
        2, largest=False
    ).values

    # Normalized distance space: Equation (3)
    H_unit = F.normalize(H, dim=-1)
    C_unit = F.normalize(C, dim=-1)

    separation = (
        torch.pdist(C_unit)
        .square()
        .mean()
        .item()
    )

    alignment = (
        torch.cdist(H_unit, C_unit)
        .square()
        .mean()
        .item()
    )

    norms = C.norm(dim=-1)

    result = {
        "dataset": dataset_name,
        "checkpoint": str(checkpoint),
        "split": "dev",
        "samples": N,
        "embedding_dim": D,
        "n_clusters": K,
        "active_clusters": int(active.sum().item()),
        "cluster_utilization":
            active.float().mean().item(),
        "largest_cluster_share": p.max().item(),
        "top5_cluster_share":
            p.topk(5).values.sum().item(),
        "entropy": entropy,
        "normalized_entropy":
            entropy / math.log(K),
        "effective_clusters": math.exp(entropy),
        "mean_nearest_distance":
            nearest_two[:, 0].mean().item(),
        "mean_assignment_margin":
            (nearest_two[:, 1]
             - nearest_two[:, 0]).mean().item(),
        "center_norm_mean": norms.mean().item(),
        "center_norm_min": norms.min().item(),
        "center_norm_max": norms.max().item(),
        "center_separation": separation,
        "behavior_alignment": alignment,
        "cluster_loss": alignment - separation
    }

    # Export cluster sizes
    table = pd.DataFrame({
        "cluster_id": list(range(K)),
        "count": counts.cpu().numpy(),
        "proportion": p.cpu().numpy()
    })

    table.to_csv(
        OUTPUT / f"{variant}_raw_cluster_counts.csv",
        index=False
    )

    H_aug = torch.cat(
        augmented_behaviors, dim=0
    )

    result["assignment_diagnostics"] = {
        "original_behavior":
            compare_distances(H, C),

        "augmented_behavior":
            compare_distances(H_aug, C)
    }

    
    result["variant"] = variant

    metric = (
        "cosine"
        if variant in ("cosine_mean", "balanced_mean")
        else "raw_euclidean"
    )

    result["actual_assignment_metric"] = metric

    result["actual_original_assignment"] = (
        result["assignment_diagnostics"]
        ["original_behavior"][metric]
    )

    result["actual_augmented_assignment"] = (
        result["assignment_diagnostics"]
        ["augmented_behavior"][metric]
    )

    result["soft_assignment_diagnostics"] = {
        "original_behavior":
            soft_assignment_statistics(H, C),

        "augmented_behavior":
            soft_assignment_statistics(H_aug, C)
    }

    print(json.dumps(result, indent=2))

    return result


results = []

for variant, name, checkpoint in EXPERIMENTS:
    results.append(
        analyze(name, checkpoint, variant)
    )

with open(
    OUTPUT / "intent_analysis.json",
    "w", encoding="utf-8"
) as f:
    json.dump(results, f, indent=2)

print("\nINTENT ANALYSIS: PASS")
print("Results:", OUTPUT)
