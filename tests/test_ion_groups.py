import numpy as np
import torch

from torchnep_qnep.ion_groups import cluster_masks, cluster_values


def distances(delta, cell, radius):
    return np.linalg.norm(delta, axis=-1)


def test_cluster_masks_shared_and_contacts():
    frame = {"species": ["Na", "Cl", "Cl", "O", "H"],
             "positions": np.array([[0., 0, 0], [1., 0, 0], [-1., 0, 0],
                                    [0., 1, 0], [0., 3, 0]]),
             "cell": np.eye(3) * 20}
    shells = {key: (2., 4.) for key in ("Na-O", "Na-H", "Cl-O", "Cl-H")}
    masks = cluster_masks(frame, shells, 1.5, True, distances)
    assert masks.dtype == np.float32
    assert masks[0, 1] == 1 and np.all(masks[1:3, 2] == 1)
    assert masks[3, 4] == 1 and masks[3, 8] == 1
    assert masks[4, 7] == 1 and masks[4, 11] == 1
    unshared = cluster_masks(frame, shells, 1.5, False, distances)
    assert unshared[3, 4] == 1 and unshared[3, 8] == 1
    frame["species"] = ["Na", "Cl", "O", "O", "H"]
    shared = cluster_masks(frame, shells, 1.5, True, distances)
    assert shared[3, 4] == .75 and shared[3, 8] == .75
    custom = cluster_masks(frame, shells, 1.5, True, distances, (1., 4., 5.))
    assert custom[3, 4] == 2 and custom[3, 8] == 2


def test_cluster_values_fractional_counts_and_empty_groups():
    counts = torch.zeros(12)
    counts[0], counts[1], counts[4] = 1, 1, .75
    errors = torch.zeros(12)
    errors[0], errors[1], errors[4] = 3, 12, 9
    ion, shell = cluster_values(errors, counts, torch.tensor([.7, .3]))
    assert torch.allclose(ion, torch.tensor(1.9))
    assert torch.allclose(shell, torch.tensor(4.))
    ion, shell = cluster_values(torch.zeros(12), torch.zeros(12), torch.tensor([.7, .3]))
    assert ion == 0 and shell == 0


def test_separate_weights_and_zero_weight_groups():
    counts = torch.zeros(12)
    errors = torch.zeros(12)
    counts[[0, 1, 2, 4, 6]] = 1
    errors[[0, 1, 2, 4, 6]] = torch.tensor([3., 12., 30., 6., 60.])
    ion, shell = cluster_values(errors, counts, torch.tensor([1., 0.]), torch.tensor([0., 1.]))
    assert ion == 4 and shell == 11
    ion, shell = cluster_values(errors, counts, torch.zeros(2), torch.zeros(2))
    assert ion == 0 and shell == 0
