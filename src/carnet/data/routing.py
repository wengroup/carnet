"""Dataset wrappers that attach model-routing metadata to configurations."""

import copy

import torch
from torch.utils.data import Dataset


class PredictionHeadDataset(Dataset):
    """Attach a fixed prediction-head index to every configuration in a dataset.

    The wrapper makes a shallow copy of each PyG data object before adding the routing
    label, leaving the cached source dataset unchanged. Unknown attributes and dataset
    statistics are delegated to the wrapped dataset.

    Args:
        dataset: Interatomic-potential dataset to wrap.
        prediction_head: Non-negative prediction-head index assigned to every
            configuration.
    """

    def __init__(self, dataset: Dataset, prediction_head: int):
        if not isinstance(prediction_head, int) or prediction_head < 0:
            raise ValueError(
                "`prediction_head` must be a non-negative integer; got "
                f"{prediction_head!r}."
            )
        self.dataset = dataset
        self.prediction_head = prediction_head

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index):
        config = copy.copy(self.dataset[index])
        config.prediction_head = torch.tensor([self.prediction_head], dtype=torch.long)

        return config

    def __getattr__(self, name):
        dataset = object.__getattribute__(self, "dataset")

        return getattr(dataset, name)
