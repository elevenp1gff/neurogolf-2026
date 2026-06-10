"""
Grid Encoder: ARC grid to 1×10×30×30 one-hot tensor.
"""
import numpy as np
from typing import List, Tuple

NUM_COLORS = 10
MAX_GRID_SIZE = 30

class GridEncoder:
    def __init__(self, num_colors=NUM_COLORS, max_size=MAX_GRID_SIZE):
        self.num_colors = num_colors
        self.max_size = max_size

    def encode(self, grid):
        h, w = len(grid), len(grid[0])
        assert h <= self.max_size and w <= self.max_size
        tensor = np.zeros((1, self.num_colors, self.max_size, self.max_size), dtype=np.float32)
        for c in range(self.num_colors):
            for r in range(h):
                for cw in range(w):
                    if grid[r][cw] == c:
                        tensor[0, c, r, cw] = 1.0
        return tensor

    def decode(self, tensor, grid_h, grid_w):
        if tensor.shape[1] == self.num_colors:
            color_grid = np.argmax(tensor[0], axis=0)
        elif tensor.shape[1] == 1:
            color_grid = tensor[0, 0].astype(np.int64)
        else:
            raise ValueError(f"Unexpected channel dim: {tensor.shape[1]}")
        return color_grid[:grid_h, :grid_w].tolist()

    def get_grid_dims(self, grid):
        return len(grid), len(grid[0])

    @staticmethod
    def grids_match(grid_a, grid_b):
        if len(grid_a) != len(grid_b): return False
        for ra, rb in zip(grid_a, grid_b):
            if ra != rb: return False
        return True

    @staticmethod
    def pixel_accuracy(pred, target):
        pred_np, target_np = np.array(pred), np.array(target)
        if pred_np.shape != target_np.shape: return 0.0
        return float(np.mean(pred_np == target_np))

    def tensor_pixel_accuracy(self, pred, target):
        if pred.shape[1] > 1:
            pc = np.argmax(pred[0], axis=0); tc = np.argmax(target[0], axis=0)
        else:
            pc = pred[0,0]; tc = target[0,0]
        mask = np.any(target[0] > 0, axis=0) if target.shape[1] > 1 else np.ones_like(tc, dtype=bool)
        if not np.any(mask): return 0.0
        return float(np.mean(pc[mask] == tc[mask]))
