"""ARC Environment: MDP wrapper for ONNX graph construction."""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple
from arc_mcts.grid_encoder import GridEncoder
from arc_mcts.onnx_builder import ONNXGraphBuilder, ONNXAction, ActionRegistry

@dataclass
class ARCTask:
    task_id: str
    train_pairs: List[Dict]
    test_pairs: List[Dict]
    @property
    def num_demos(self): return len(self.train_pairs)

@dataclass
class EnvState:
    builder: ONNXGraphBuilder
    intermediate_tensors: List[np.ndarray]
    pixel_accuracies: List[float]
    exact_matches: List[bool]
    total_reward: float = 0.0
    done: bool = False
    depth: int = 0

class ARCEnvironment:
    def __init__(self, task, max_depth=50, reward_type="dense", exact_match_bonus=100.0):
        self.task = task
        self.max_depth = max_depth
        self.reward_type = reward_type
        self.exact_match_bonus = exact_match_bonus
        self.encoder = GridEncoder()
        self.action_registry = ActionRegistry()
        self.demo_inputs, self.demo_targets, self.demo_target_grids, self.demo_target_dims = [], [], [], []
        for pair in task.train_pairs:
            self.demo_inputs.append(self.encoder.encode(pair["input"]))
            self.demo_targets.append(self.encoder.encode(pair["output"]))
            self.demo_target_grids.append(pair["output"])
            self.demo_target_dims.append(self.encoder.get_grid_dims(pair["output"]))
        self._state = None

    def reset(self):
        builder = ONNXGraphBuilder()
        intermediates = [inp.copy() for inp in self.demo_inputs]
        accs, matches = self._eval(intermediates)
        self._state = EnvState(builder=builder, intermediate_tensors=intermediates, pixel_accuracies=accs, exact_matches=matches)
        return self._state

    def step(self, action):
        state = self._state
        prev_accs = state.pixel_accuracies.copy()
        if not state.builder.apply_action(action):
            return state, -0.01, False, {"valid": False}
        new_ints = []
        for inp in self.demo_inputs:
            r = state.builder.execute_safe(inp)
            if r is None: return state, -0.05, False, {"valid": False, "error": "exec_failed"}
            new_ints.append(r)
        accs, matches = self._eval(new_ints)
        reward = self._reward(prev_accs, accs, matches)
        state.intermediate_tensors = new_ints
        state.pixel_accuracies = accs
        state.exact_matches = matches
        state.total_reward += reward
        state.depth += 1
        state.done = all(matches) or state.depth >= self.max_depth
        return state, reward, state.done, {"valid": True, "mean_accuracy": float(np.mean(accs)), "depth": state.depth}

    def get_valid_actions(self):
        if self._state is None: return []
        return self.action_registry.get_valid_actions(self._state.builder.current_shape, self._state.builder.current_dtype)

    def _eval(self, intermediates):
        accs, matches = [], []
        for inter, tgt, tgt_grid, (h,w) in zip(intermediates, self.demo_targets, self.demo_target_grids, self.demo_target_dims):
            try:
                acc = self.encoder.tensor_pixel_accuracy(inter, tgt)
                pred_grid = self.encoder.decode(inter, h, w)
                match = self.encoder.grids_match(pred_grid, tgt_grid)
            except:
                acc = 0.0; match = False
            accs.append(acc); matches.append(match)
        return accs, matches

    def _reward(self, prev_accs, curr_accs, curr_matches):
        if self.reward_type == "sparse":
            return self.exact_match_bonus if all(curr_matches) else 0.0
        delta = float(np.mean(curr_accs)) - float(np.mean(prev_accs))
        # Shape bonus: reward getting closer to target shape
        shape_bonus = 0.0
        if hasattr(self._state, 'builder'):
            target_shape = [1, 10, 30, 30]
            curr_shape = self._state.builder.current_shape
            if len(curr_shape) == len(target_shape):
                shape_match = np.mean([1.0 - abs(c-t)/max(c,t,1) for c,t in zip(curr_shape, target_shape)])
                shape_bonus = shape_match * 0.01
        if self.reward_type == "dense": return delta + shape_bonus
        return delta + shape_bonus + (self.exact_match_bonus if all(curr_matches) else 0.0)

def load_arc_tasks(split="training"):
    import json, os
    tasks = []
    data_dir = "mcts_source/data/training"
    if os.path.exists(data_dir):
        for fn in sorted(os.listdir(data_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(data_dir, fn)) as f:
                    d = json.load(f)
                tasks.append(ARCTask(task_id=fn.replace(".json",""), train_pairs=d.get("train",[]), test_pairs=d.get("test",[])))
    return tasks

def sort_tasks_by_difficulty(tasks):
    return sorted(tasks, key=lambda t: t.num_demos * max(len(t.train_pairs[0]["input"]) if t.train_pairs else 0, 1))
