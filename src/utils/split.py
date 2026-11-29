"""
Group-aware, stratified train/val/test split (same logic as notebooks/ml.ipynb).

Whole split_groups go into one set, so similar images never end up in two sets. val and test
get exactly the requested number of images, with the class mix of the rows being split; train
gets the rest.
"""
import numpy as np
import pandas as pd

from src.utils.audit import audited
from src.utils.dataset import ImageClassificationDataset


def label_quotas(labels: pd.Series, n: int) -> dict:
    """Images per label in a set of size n, proportional to `labels` (largest remainder, so they sum to n)."""
    frac = labels.value_counts(normalize=True).sort_index()
    raw = frac * n
    quota = np.floor(raw).astype(int)
    quota[(raw - quota).sort_values(ascending=False).index[: n - quota.sum()]] += 1
    return quota.to_dict()


def take_groups(pool: pd.DataFrame, n: int, seed) -> list:
    """
    Picks whole split_groups from `pool`, in random order, until they hold exactly n images.
    A group is skipped when it would overshoot n or any label's quota, so the set keeps
    the class mix of `pool`. The many singleton groups fill the last places exactly.
    """
    rng = np.random.default_rng(seed)
    quota = label_quotas(pool["label"], n)
    left = n
    label_counts = pool.groupby("split_group")["label"].value_counts().unstack(fill_value=0)
    chosen = []
    for group in rng.permutation(label_counts.index.to_numpy()):
        if left == 0:
            break
        counts = label_counts.loc[group]
        counts = counts[counts > 0]
        if counts.sum() > left or any(counts[l] > quota[l] for l in counts.index):
            continue
        chosen.append(group)
        left -= int(counts.sum())
        for l in counts.index:
            quota[l] -= int(counts[l])
    if left:
        raise ValueError(f"Could not fill {n} images from whole groups ({left} short)")
    return chosen


@audited("split")
def split_dataset(dataset: ImageClassificationDataset, val_size=5000, test_size=5000, seed=0):
    """
    Splits the rows marked neither 'drop' nor 'review' into 'train', 'val' and 'test' and stores
    the result in the manifest's 'split' column (other rows get ''). Any earlier split is replaced.

    test is filled first (with `seed`), then val (with `seed + 1`) from what is left; train gets the rest.

    Returns:
    - dict for the audit log: images per set and the number of 'review' rows excluded
    """
    manifest = dataset._manifest
    usable = ~manifest["action"].isin(["drop", "review"])
    pool = manifest.loc[usable, ["label", "split_group"]].copy()
    pool["label"] = pool["label"].astype(int)
    if val_size + test_size > len(pool):
        raise ValueError(f"val_size + test_size = {val_size + test_size} is more than the {len(pool)} images to split")

    split = pd.Series("train", index=pool.index)
    remaining = pool
    for name, size, set_seed in [("test", test_size, seed), ("val", val_size, None if seed is None else seed + 1)]:
        in_set = remaining["split_group"].isin(take_groups(remaining, size, set_seed))
        split[remaining.index[in_set]] = name
        remaining = remaining[~in_set]

    manifest["split"] = ""
    manifest.loc[split.index, "split"] = split
    dataset.save_manifest()

    counts = split.value_counts()
    return {
        "train": int(counts.get("train", 0)),
        "val": int(counts.get("val", 0)),
        "test": int(counts.get("test", 0)),
        "review_excluded": int((manifest["action"] == "review").sum()),
    }
