import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-capacity spatially stratified replay buffer of past samples. Samples are keyed by the voxel (of side `cell`)
    that contains them. When the buffer is full a random sample is dropped from the currently most populated voxel,
    so the buffer stays spread over everything that has been mapped instead of favouring dense regions.
    """

    def __init__(self, capacity: int, cell: float, seed: int = 0) -> None:
        """
        :param capacity: maximum number of samples kept
        :param cell: voxel side length, in the units of the stored positions
        :param seed: seed of the random choice of the dropped sample
        """
        self.capacity = int(capacity)
        self.cell = float(cell)
        self.rng = np.random.default_rng(seed)
        self.X, self.Y = [], []

    def __len__(self) -> int:
        return len(self.X)

    def add(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        """
        Add samples one at a time, dropping from the most populated voxel whenever the capacity is exceeded.

        :param X: [N,3] positions
        :param Y: [N,3] observed field
        """
        for x, y in zip(X.detach(), Y.detach()):
            self.X.append(x)
            self.Y.append(y)
            if len(self.X) > self.capacity:
                keys = np.floor(torch.stack(self.X).cpu().numpy() / self.cell).astype(np.int64)
                _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
                members = np.flatnonzero(inv.ravel() == np.argmax(counts))
                drop = int(self.rng.choice(members))
                del self.X[drop], self.Y[drop]

    def tensors(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        :return: the stored positions [M,3] and field [M,3], or (None, None) when the buffer is empty
        """
        if not self.X:
            return None, None
        return torch.stack(self.X), torch.stack(self.Y)
