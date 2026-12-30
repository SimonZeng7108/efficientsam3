"""UI-independent regressions; no checkpoint or network required."""

import numpy as np
import pytest
import torch
from PIL import Image

from demos.efficientsam3_gradio.app import run_request
from demos.efficientsam3_gradio.core import (
    binary_reference,
    describe_instances,
    overlay_image,
    prediction_from_state,
    prepare_image,
    union_mask,
)


def state():
    masks = torch.zeros(2, 1, 3, 5, dtype=torch.bool)
    masks[0, 0, 0, 0] = True
    masks[1, 0, 1, 1:4] = True
    return {
        "masks": masks,
        "scores": torch.tensor([0.2, 0.8]),
        "boxes": torch.tensor([[0, 0, 1, 1], [1, 1, 4, 2]]),
    }


def test_prediction_order_and_alignment():
    pred = prediction_from_state(state(), (5, 3), 0.1)
    rows = describe_instances(pred)
    assert rows[0][1:] == [0.8, 3, 1.0, 1.0, 4.0, 2.0]
    assert rows[1][1:] == [0.2, 1, 0.0, 0.0, 1.0, 1.0]
    assert union_mask(pred).sum() == 4


def test_empty_prediction_preserves_rectangular_image():
    pred = prediction_from_state(
        {
            "masks": torch.zeros(0, 1, 3, 5, dtype=torch.bool),
            "scores": torch.empty(0),
            "boxes": torch.empty(0, 4),
        },
        (5, 3),
        0.1,
    )
    assert union_mask(pred).shape == (3, 5)
    assert not union_mask(pred).any()
    img = Image.new("RGB", (5, 3), (33, 44, 55))
    np.testing.assert_array_equal(overlay_image(img, pred), img)
    assert describe_instances(pred) == []


@pytest.mark.parametrize(
    "change",
    [
        {"scores": torch.tensor([0.2])},
        {"boxes": torch.empty(3, 4)},
        {"scores": torch.tensor([0.2, float("nan")])},
        {"scores": torch.tensor([0.2, 1.1])},
        {"masks": torch.empty(2, 1, 5, 3, dtype=torch.bool)},
        {"masks": torch.zeros(2, 1, 3, 5)},
    ],
)
def test_invalid_model_output(change):
    with pytest.raises(ValueError):
        prediction_from_state(state() | change, (5, 3), 0.1)


def test_overlay_only_changes_mask_pixels():
    pred = prediction_from_state(state(), (5, 3), 0.1)
    img = Image.new("RGB", (5, 3), (33, 44, 55))
    out = np.asarray(overlay_image(img, pred, 0.5))
    np.testing.assert_array_equal(
        out[~union_mask(pred)], np.asarray(img)[~union_mask(pred)]
    )
    assert np.any(out[union_mask(pred)] != np.asarray(img)[union_mask(pred)])
    np.testing.assert_array_equal(overlay_image(img, pred, 0), img)


def test_reference_validation_and_image_limit():
    with pytest.raises(ValueError, match="dimensions"):
        binary_reference(Image.new("L", (3, 5)), (5, 3))
    with pytest.raises(ValueError, match="pixel values"):
        binary_reference(Image.new("L", (5, 3), 127), (5, 3))
    with pytest.raises(ValueError, match="black and white"):
        binary_reference(Image.new("RGB", (5, 3), (255, 0, 0)), (5, 3))
    with pytest.raises(ValueError, match="megapixels"):
        prepare_image(Image.new("RGB", (2000, 2000)))
    assert binary_reference(Image.new("L", (5, 3), 1), (5, 3)).all()


def test_request_uses_original_pixels_and_real_metric():
    class FakeSegmenter:
        device = "cpu"

        def predict(self, image, prompt, threshold):
            assert image.size == (5, 3)
            assert prompt == "dog"
            assert threshold == 0.5
            return prediction_from_state(state(), image.size, 0.1)

    image = Image.new("RGB", (5, 3))
    reference = np.zeros((3, 5), dtype=np.uint8)
    reference[1, 1:4] = 255
    overlay, mask, rows, report = run_request(
        FakeSegmenter(), image, "dog", 0.5, 0.45, Image.fromarray(reference)
    )
    assert mask.size == overlay.size == (5, 3)
    assert len(rows) == 2
    assert report["union_iou"] == 0.75
    assert report["union_dice"] == pytest.approx(6 / 7)
    assert set(np.unique(mask)) == {0, 255}
