
"""MovieLens 1M Top-K preprocessing.

Adapted from ReChorus MovieLens-1M.ipynb,
commit c164ec4.

Keep the official filtering, chronological splitting,
ID mapping and negative sampling rules.
"""

import json
import hashlib
from pathlib import Path
from datetime import timezone, timedelta

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "ml-1m" / "ratings.dat"

MIN_CORE = 5
POSITIVE_RATING = 4
NEG_ITEMS = 99

TZ = timezone(timedelta(hours=8))

OUTPUTS = [
    "train.csv", "dev.csv", "test.csv",
    "user2newid.json", "item2newid.json",
    "preprocessing_manifest.json"
]

# Avoid accidentally overwriting existing datasets
for name in OUTPUTS:
    if (ROOT / name).exists():
        raise FileExistsError(
            f"Output already exists: {name}"
        )


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


# ==================================================
# 1. Load raw ratings
# ==================================================

print("\n[1] Loading raw ratings")

df = pd.read_csv(
    RAW,
    sep="::",
    engine="python",
    header=None,
    names=["uid", "iid", "rating", "time"],
    dtype={
        "uid": str,
        "iid": str,
        "rating": int,
        "time": np.int64
    }
)

raw_count = len(df)
assert raw_count == 1000209

df["label"] = (
    df["rating"] >= POSITIVE_RATING
).astype(int)

print("Raw interactions:", raw_count)
print("Raw users:", df["uid"].nunique())
print("Raw items:", df["iid"].nunique())
print("Raw positives:", int(df["label"].sum()))


# ==================================================
# 2. Iterative 5-core filtering
# ==================================================

print("\n[2] Iterative 5-core filtering")

round_id = 0

while True:

    round_id += 1

    positive = df.loc[df["label"] == 1]

    user_freq = positive["uid"].value_counts()
    item_freq = positive["iid"].value_counts()

    valid_users = user_freq[
        user_freq >= MIN_CORE
    ].index

    valid_items = item_freq[
        item_freq >= MIN_CORE
    ].index

    filtered = df.loc[
        df["uid"].isin(valid_users)
        & df["iid"].isin(valid_items)
    ].copy()

    print(
        f"Round {round_id}: "
        f"rows={len(filtered)}, "
        f"users={filtered['uid'].nunique()}, "
        f"items={filtered['iid'].nunique()}"
    )

    if len(filtered) == len(df):
        df = filtered
        break

    df = filtered

    if df.empty:
        raise RuntimeError("Empty dataset after filtering")

core_count = len(df)

positive = df.loc[df["label"] == 1]

assert positive.groupby("uid").size().min() >= MIN_CORE
assert positive.groupby("iid").size().min() >= MIN_CORE


# ==================================================
# 3. Generate temporal context
# ==================================================

print("\n[3] Temporal context")

local_time = pd.to_datetime(
    df["time"], unit="s", utc=True
).dt.tz_convert(TZ)

df["c_hour_c"] = local_time.dt.hour
df["c_weekday_c"] = local_time.dt.weekday

h = df["c_hour_c"]

df["c_period_c"] = np.select(
    [
        h.between(5, 8),
        h.between(9, 10),
        h.between(11, 12),
        h.between(13, 15),
        h.between(16, 17),
        h.between(18, 19),
        h.between(20, 21),
        h.between(22, 23)
    ],
    list(range(8)),
    default=8
)

days = local_time.dt.normalize()

df["c_day_f"] = (
    days - days.min()
).dt.days

# Retain positive interactions only for Top-K
pos = df.loc[df["label"] == 1].copy()

print("Positive 5-core interactions:", len(pos))
print("Positive users:", pos["uid"].nunique())
print("Positive items:", pos["iid"].nunique())


# ==================================================
# 4. Official temporal splitting
# ==================================================

print("\n[4] Chronological splitting")

max_day = int(pos["c_day_f"].max())

split1 = int(max_day * 0.8)
split2 = int(max_day * 0.9)

train = pos.loc[
    pos["c_day_f"] <= split1
].copy()

remaining = pos.loc[
    pos["c_day_f"] > split1
].sort_values(
    "time", kind="mergesort"
)

dev = remaining.loc[
    remaining["c_day_f"] <= split2
].copy()

test = remaining.loc[
    remaining["c_day_f"] > split2
].copy()

# Remove unseen users and items in dev/test
train_u = set(train["uid"])
train_i = set(train["iid"])

dev_before = len(dev)
test_before = len(test)

dev = dev.loc[
    dev["uid"].isin(train_u)
    & dev["iid"].isin(train_i)
].copy()

test = test.loc[
    test["uid"].isin(train_u)
    & test["iid"].isin(train_i)
].copy()

assert len(train) > 0
assert len(dev) > 0
assert len(test) > 0

assert train["time"].max() < dev["time"].min()
assert dev["time"].max() < test["time"].min()

print("Split day 1:", split1)
print("Split day 2:", split2)
print("Removed dev cold-start rows:", dev_before - len(dev))
print("Removed test cold-start rows:", test_before - len(test))


# ==================================================
# 5. Continuous user and item ID mapping
# ==================================================

print("\n[5] ID mapping")

all_df = pd.concat(
    [train, dev, test],
    ignore_index=True
)

user_map = {
    uid: i + 1
    for i, uid in enumerate(
        sorted(all_df["uid"].unique())
    )
}

item_map = {
    iid: i + 1
    for i, iid in enumerate(
        sorted(all_df["iid"].unique())
    )
}

for part in [train, dev, test, all_df]:

    part["user_id"] = part["uid"].map(user_map)
    part["item_id"] = part["iid"].map(item_map)

print("Mapped users:", len(user_map))
print("Mapped items:", len(item_map))

clicked = all_df.groupby(
    "user_id"
)["item_id"].agg(set).to_dict()

all_items = all_df["item_id"].unique()


# ==================================================
# 6. Fixed evaluation negative sampling
# ==================================================

def generate_negative(part, seed):

    rng = np.random.RandomState(seed)

    # Same initial sampling approach as official notebook
    neg = rng.choice(
        all_items,
        size=(len(part), NEG_ITEMS)
    )

    for i, uid in enumerate(part["user_id"].values):

        forbidden = clicked[uid]

        if len(all_items) - len(forbidden) < NEG_ITEMS:
            raise ValueError(
                f"Insufficient negatives for user {uid}"
            )

        assigned = set()

        for j in range(NEG_ITEMS):

            candidate = int(neg[i, j])

            while (
                candidate in forbidden
                or candidate in assigned
            ):
                candidate = int(rng.choice(all_items))

            neg[i, j] = candidate
            assigned.add(candidate)

        assert len(assigned) == NEG_ITEMS
        assert assigned.isdisjoint(forbidden)

    return neg.tolist()


print("\n[6] Sampling evaluation candidates")

print("Generating dev negatives, seed=1")
dev["neg_items"] = generate_negative(dev, seed=1)

print("Generating test negatives, seed=2")
test["neg_items"] = generate_negative(test, seed=2)


# ==================================================
# 7. Save ReChorus datasets
# ==================================================

print("\n[7] Saving datasets")

columns = [
    "user_id",
    "item_id",
    "time",
    "c_hour_c",
    "c_weekday_c",
    "c_period_c",
    "c_day_f"
]

splits = {
    "train": train,
    "dev": dev,
    "test": test
}

stats = {}

for name, part in splits.items():

    fields = columns.copy()

    if name != "train":
        fields.append("neg_items")

    path = ROOT / f"{name}.csv"

    part[fields].to_csv(
        path,
        sep="\t",
        index=False
    )

    stats[name] = {
        "interactions": len(part),
        "users": int(part["user_id"].nunique()),
        "items": int(part["item_id"].nunique()),
        "min_time": int(part["time"].min()),
        "max_time": int(part["time"].max()),
        "sha256": sha256(path)
    }

    print(
        f"{name}: "
        f"rows={stats[name]['interactions']}, "
        f"users={stats[name]['users']}, "
        f"items={stats[name]['items']}"
    )


# Save original-to-new ID mapping
for name, mapping in [
    ("user2newid.json", user_map),
    ("item2newid.json", item_map)
]:
    with open(
        ROOT / name, "w", encoding="utf-8"
    ) as f:
        json.dump(mapping, f, indent=2)


# ==================================================
# 8. Reproducibility manifest
# ==================================================

manifest = {
    "source": "GroupLens MovieLens 1M",
    "reference": "ReChorus c164ec4 MovieLens-1M.ipynb",
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "raw_sha256": sha256(RAW),
    "raw_interactions": raw_count,
    "core_interactions": core_count,
    "positive_core_interactions": len(pos),
    "positive_rating_threshold": POSITIVE_RATING,
    "min_core": MIN_CORE,
    "timezone": "UTC+08:00",
    "split_day_1": split1,
    "split_day_2": split2,
    "negative_items": NEG_ITEMS,
    "dev_seed": 1,
    "test_seed": 2,
    "removed_dev_cold_start": dev_before - len(dev),
    "removed_test_cold_start": test_before - len(test),
    "splits": stats
}

with open(
    ROOT / "preprocessing_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(manifest, f, indent=2)

print("\n" + "=" * 60)
print("PREPROCESSING: PASS")
print("MANIFEST SAVED")
print("=" * 60)
