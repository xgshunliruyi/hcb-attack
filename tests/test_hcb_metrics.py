import torch

from mnist_hcb import metrics_from_predictions


def test_target_class_excluded_and_non_target_errors_not_fpr():
    labels = torch.tensor([0, 1, 2, 3])
    predictions = {
        "clean": torch.tensor([0, 1, 2, 3]),
        "low_green": torch.tensor([0, 1, 2, 3]),
        "low_green_trigger": torch.tensor([0, 0, 7, 3]),
        "high_green": torch.tensor([0, 8, 0, 3]),
        "high_green_trigger": torch.tensor([0, 0, 5, 0]),
    }
    metrics = metrics_from_predictions(predictions, labels, target=0)
    assert abs(metrics["asr"] - 200 / 3) < 1e-5
    assert abs(metrics["fpr_es"] - 100 / 3) < 1e-5
    assert abs(metrics["fpr_nes"] - 100 / 3) < 1e-5
    # Predictions 7/8 are errors, but never count as target-class false positives.


if __name__ == "__main__":
    test_target_class_excluded_and_non_target_errors_not_fpr()
    print("metric tests passed")
