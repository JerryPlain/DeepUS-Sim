"""The small head that is trained on the frozen SAM2 features (the encoder itself is not needed here)."""
import csv

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from deepussim.downstream.sam2_seg import LiverSet, limited_indices, predict, train_head


def split(root, name, images, masks):
    (root / name).mkdir(parents=True)
    np.save(root / name / "images.npy", images)
    np.save(root / name / "masks.npy", masks)
    with (root / name / "meta.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frame", "is_positive"])
        w.writerows([["scan1", i, int(m.any())] for i, m in enumerate(masks)])


def test_head_learns_a_mask_and_settles(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    masks = np.zeros((16, 64, 64), np.uint8)
    for m in masks[:12]:                                                                    # the last four are negatives
        y, x = rng.integers(8, 32, 2)
        m[y:y + 24, x:x + 24] = 1
    split(tmp_path, "train", (masks * 255).astype(np.uint8), masks)
    picked, aside = limited_indices(tmp_path, n_pos=8, n_neg=4, seed=0, val_sweeps=0)
    assert len(set(picked)) == 12 and sum(masks[i].any() for i in picked) == 8 and len(aside) == 0

    def embed(x):                                                                           # stands in for the encoder
        return torch.nn.functional.adaptive_avg_pool2d(x, 16).repeat(1, 4, 1, 1)

    data = LiverSet(tmp_path, "train", picked).encode(embed, "cpu")
    assert len(data) == 12 and data.features.shape == (12, 12, 16, 16) and data.low.shape == (12, 1, 256, 256)
    seen = []

    def score(step, loss, head):
        seen.append((step, loss))
        return -loss

    best, last = train_head(data.features, data.low, steps=40, batch=4, lr=3e-3, every=20, score=score)
    assert [step for step, _ in seen] == [20, 40] and seen[1][1] < seen[0][1]
    truth = data.masks.astype(bool)
    for head in (best, last):
        found = predict(head, data.features, masks.shape[1:])
        assert 2 * (found & truth).sum() / (found.sum() + truth.sum()) > 0.9


def test_the_best_state_is_kept_and_the_last_one_as_well():
    torch.manual_seed(0)
    features, low, states = torch.randn(8, 12, 16, 16), (torch.rand(8, 1, 256, 256) > 0.5).float(), []

    def score(step, loss, head):                                                            # the first state is the best
        states.append(head.out.weight.detach().clone())
        return -step

    best, last = train_head(features, low, steps=4, batch=4, every=2, score=score)
    assert torch.equal(best.out.weight, states[0]) and torch.equal(last.out.weight, states[1])
    assert not torch.equal(states[0], states[1])


def test_fewer_real_frames_are_a_part_of_the_many(tmp_path):
    masks = np.zeros((40, 8, 8), np.uint8)
    masks[::2] = 1
    split(tmp_path, "train", masks, masks)
    few, many = (limited_indices(tmp_path, n, n, seed=3, val_sweeps=0)[0] for n in (2, 10))
    assert set(few) < set(many) and len(few) == 4 and sum(masks[i].any() for i in few) == 2


def test_floor_is_the_mask_that_ignores_the_picture():
    from concurrent.futures import ThreadPoolExecutor

    from train_segmentation import same_mask_for_all

    train, test = np.zeros((10, 40, 40), bool), np.zeros((2, 40, 40), bool)
    train[:, 10:30, 10:20] = True                                                           # always there
    train[:2, 10:30, 20:30] = True                                                          # seldom: not worth a guess
    test[0, 10:30, 10:20] = True
    test[1, 10:30, 20:30] = True
    with ThreadPoolExecutor(2) as pool:
        floor = same_mask_for_all(train, test, 1.0, pool)
    assert floor["share"] > 0.2 and floor["dice_pos"] == pytest.approx(0.5) and 0.5 <= floor["nsd_pos"] < 0.8
