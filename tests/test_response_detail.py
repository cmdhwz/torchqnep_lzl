import numpy as np
import pytest
import torch

from torchnep_qnep.response_detail import ResponseDetail


@pytest.mark.parametrize("radii", [None, {}, {"H-Cl": 1}, {"Na-H": True}, {"Cl-H": 0},
                                   {"Cl-O": -1}, {"Na-O": np.nan}, {"Na-Cl": np.inf}])
def test_invalid_radii(radii):
    with pytest.raises(ValueError):
        ResponseDetail(radii)


def test_radial_bins_reset_and_target_mask():
    detail = ResponseDetail({"Cl-H": 2.})
    masks = np.zeros((4, 8))
    masks[:2, 3] = 1
    masks[2, 2] = 1
    delta = np.array([[0., -8., 0.], [3., 0., 0.], [1., 1., 0.], [0., 0., 0.]])
    detail.add(4, delta, masks, np.eye(3)*10, "cpu", torch.float32)
    pred = torch.tensor([[3., 5., 4.], [2., 0., 0.], [9., 9., 9.], [9., 9., 9.]])
    ref = torch.zeros_like(pred)
    ref[0, 1] = 3.
    for repeats in (2, 1):
        for _ in range(repeats):
            detail.accumulate(4, pred, ref)
        groups = detail.finish()["sr_oh"]
        assert set(groups) == {"Cl-H"}
        bins = groups["Cl-H"]
        assert bins["inner"]["atoms"] == repeats
        assert bins["inner"]["parallel_rmse"] == pytest.approx(2.)
        assert bins["inner"]["transverse_rmse"] == pytest.approx(np.sqrt(25/2))
        assert bins["outer"]["relative"] is None
        assert bins["all"]["atoms"] == 2*repeats
        assert bins["all"]["rmse"] == pytest.approx(np.sqrt(33/6))
        assert bins["all"]["relative"] == pytest.approx(np.sqrt(33/9))


def test_skew_minimum_image_directed_ii_and_lr():
    cell = np.array([[10., 0., 0.], [9., 2., 0.], [0., 0., 30.]])
    # Fractional (0.49, 0.49, 0) is closest to the second lattice vector.
    delta = np.array([[9.31, .98, 0.], [0., 1., 0.], [9.31, .98, 12.]])
    masks = np.zeros((3, 16))
    masks[:2, 10] = .5
    masks[2, 14] = 1.
    detail = ResponseDetail({"Cl-Na": 1.1})
    detail.add(0, delta, masks, cell, "cpu", torch.float32)
    pred = torch.tensor([[.31, -1.02, 0.], [0., 1., 0.], [.31, -1.02, 12.]])
    detail.accumulate(0, pred, torch.zeros_like(pred))
    groups = detail.finish()
    sr = groups["sr_ii"]["Cl-Na"]
    assert sr["inner"]["atoms"] == 2
    assert sr["inner"]["transverse_rmse"] == pytest.approx(0., abs=1e-6)
    assert sr["outer"]["atoms"] == 0
    assert sr["outer"]["rmse"] is None
    lr = groups["lr_ii"]["Cl-Na"]["outer"]
    assert lr["atoms"] == 1
    assert lr["parallel_rmse"] == pytest.approx(np.linalg.norm([.31, -1.02, 12.]))
