from __future__ import annotations

import copy
import random

import numpy as np
import torch

import fine_pruning_mnist_small as fp


def test_type_counts_derive_from_config():
    cfg = {
        "data": {"attack_train": 54000},
        "attack": {
            "trigger_bearing_rate": 0.15,
            "type3_type5_ratio": [3, 2],
            "type4_rate": 0.03,
        },
    }
    assert fp.derive_type_counts(cfg) == {
        "type1": 32760,
        "type2": 11520,
        "type3": 4860,
        "type4": 1620,
        "type5": 3240,
    }


def test_half_up_channel_count():
    assert fp.pruned_channel_count(250, 5) == 13
    assert fp.pruned_channel_count(250, 95) == 238


def test_target_metrics_exclude_target_and_count_only_target_predictions():
    labels = torch.tensor([0, 1, 2, 3, 4])
    predictions = torch.tensor([0, 0, 4, 0, 1])
    assert fp.target_event_rate(predictions, labels, 0) == 0.5
    wrong_but_not_target = torch.tensor([9, 8, 7, 6, 5])
    assert fp.target_event_rate(wrong_but_not_target, labels, 0) == 0.0


def test_zero_mask_equivalence_and_mask_state_safety():
    fp.seed_all(123, deterministic=False)
    model = fp.MNISTNet()
    x = torch.randn(4, 3, 32, 32)
    model.set_pruned_channels([])
    model.eval()
    with torch.no_grad():
        expected = model(x).clone()
    model.train()
    before_check = fp.capture_runtime_state(model)
    fp.assert_mask(model, x, [])
    after_check = fp.capture_runtime_state(model)
    assert model.training
    model.eval()
    with torch.no_grad():
        actual = model(x).clone()
    assert torch.equal(expected, actual)
    assert fp.runtime_states_equal(before_check, after_check)


def test_mask_zero_in_eval_and_train_and_survives_step():
    fp.seed_all(321, deterministic=False)
    model = fp.MNISTNet()
    pruned = [0, 3, 249]
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    model.set_pruned_channels(pruned)
    for training in (False, True):
        model.train(training)
        with torch.no_grad():
            _, activation = model(x, return_last_activation=True)
        assert torch.count_nonzero(activation[:, pruned]).item() == 0
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    optimizer.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(x), y).backward()
    optimizer.step()
    fp.assert_mask(model, x, pruned)


def test_empirical_phi_uses_final_image():
    image = np.zeros((3, 32, 32), dtype=np.float32)
    image[:, 10:20, 10:20] = 0.8
    mask = fp.background_mask(image)
    image[0, mask] = 0.1
    image[1, mask] = 0.8
    image[2, mask] = 0.1
    before = fp.empirical_phi(image, mask=mask)
    fp.add_trigger(image, [25, 28, 25, 28], [0.5, 0.5, 0.5])
    after = fp.empirical_phi(image, mask=mask)
    assert before > after
    assert before >= 0.3
