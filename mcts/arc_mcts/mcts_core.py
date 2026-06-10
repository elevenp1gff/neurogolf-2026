"""MCTS Core: AlphaZero-style search with PUCT + Gumbel-Top-K."""
import math, numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
from arc_mcts.onnx_builder import ONNXAction

@dataclass
class MCTSConfig:
    n_simulations: int = 50
    max_depth: int = 50
    c_puct: float = 1.25
    top_k_actions: int = 5
    use_gumbel: bool = True
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    use_transposition_table: bool = True
    temperature: float = 1.0
    temperature_drop_step: int = 30

class MCTSNode:
    __slots__ = ["state_hash","visit_count","value_sum","children","is_expanded","valid_actions","action_priors","depth","is_terminal","terminal_reward"]
    def __init__(self, state_hash, valid_actions, action_priors=None, depth=0):
        self.state_hash = state_hash
        self.valid_actions = valid_actions
        self.action_priors = action_priors
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}
        self.is_expanded = False
        self.depth = depth
        self.is_terminal = False
        self.terminal_reward = 0.0
    @property
    def q_value(self):
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0
    def get_child_prior(self, idx):
        if self.action_priors is None or idx >= len(self.action_priors):
            return 1.0 / max(1, len(self.valid_actions))
        return float(self.action_priors[idx])

class TranspositionTable:
    def __init__(self):
        self._table = {}
        self.hits = 0
        self.misses = 0
    def get(self, h): return self._table.get(h)
    def put(self, h, node): self._table[h] = node; self.misses += 1
    def get_or_create(self, h, valid_actions, priors=None, depth=0):
        n = self.get(h)
        if n: self.hits += 1; return n, False
        n = MCTSNode(h, valid_actions, priors, depth)
        self.put(h, n)
        return n, True

def gumbel_top_k(logits, k, rng):
    g = -np.log(-np.log(rng.uniform(size=len(logits)) + 1e-8) + 1e-8)
    return np.argsort(logits + g)[-k:]

def softmax(x):
    e = np.exp(x - np.max(x))
    s = e.sum()
    return e / s if s > 0 else np.ones_like(x) / len(x)

class NeuralGuidedMCTS:
    def __init__(self, policy_value_fn=None, env=None, config=MCTSConfig(), rng_seed=42):
        self.pvfn = policy_value_fn
        self.env = env
        self.config = config
        self.rng = np.random.default_rng(rng_seed)
        self.tt = TranspositionTable() if config.use_transposition_table else None
        self.total_simulations = 0

    def search(self, env_state, step_number=0):
        valid_actions = self.env.get_valid_actions()
        if not valid_actions:
            return ONNXAction(OpType.IDENTITY, {}, "fallback"), {}
        if self.pvfn:
            priors, root_value = self.pvfn(env_state)
        else:
            priors = np.ones(len(valid_actions)) / len(valid_actions)
            root_value = 0.0
        priors = priors / priors.sum() if priors.sum() > 0 else np.ones(len(valid_actions))/len(valid_actions)
        root = MCTSNode("root", valid_actions, priors, env_state.depth)
        if self.config.dirichlet_eps > 0:
            noise = self.rng.dirichlet([self.config.dirichlet_alpha]*len(valid_actions))
            root.action_priors = (1-self.config.dirichlet_eps)*priors + self.config.dirichlet_eps*noise
        for _ in range(self.config.n_simulations):
            self._simulate(root, env_state)
        return self._select_final(root, step_number)

    def _simulate(self, root, env_state):
        node = root
        path = []
        builder = env_state.builder.clone()
        while node.is_expanded and node.children:
            idx = self._select_child(node)
            if idx not in node.children: break
            path.append((node, idx))
            builder.apply_action(node.valid_actions[idx])
            node = node.children[idx]
        if not node.is_expanded and not node.is_terminal:
            value = self._expand(node, builder, env_state)
        elif node.is_terminal:
            value = node.terminal_reward
        else:
            value = node.q_value
        for n, _ in reversed(path):
            n.visit_count += 1
            n.value_sum += value
            value *= self.config.value_discount if hasattr(self.config, 'value_discount') else 0.99
        self.total_simulations += 1

    def _select_child(self, node):
        best_score, best_idx = -float("inf"), -1
        sqrt_total = math.sqrt(sum(node.children[a].visit_count for a in node.children) + 1)
        candidates = list(node.children.keys())
        for idx in candidates:
            child = node.children[idx]
            q = child.q_value
            n_child = child.visit_count
            prior = node.get_child_prior(idx)
            score = q + self.config.c_puct * prior * sqrt_total / (1 + n_child)
            if score > best_score:
                best_score = score; best_idx = idx
        return best_idx

    def _expand(self, node, builder, env_state):
        from arc_mcts.onnx_builder import ActionRegistry
        registry = ActionRegistry()
        valid_actions = registry.get_valid_actions(builder.current_shape, builder.current_dtype)
        if not valid_actions:
            node.is_terminal = True; node.is_expanded = True; return 0.0
        node.valid_actions = valid_actions
        n = len(valid_actions)
        if self.pvfn:
            priors, value = self.pvfn(env_state)
            if len(priors) != n:
                priors = np.ones(n) / n
            priors = priors / priors.sum() if priors.sum() > 0 else np.ones(n)/n
        else:
            priors = np.ones(n)/n; value = 0.0
        node.action_priors = priors
        k = min(self.config.top_k_actions, n)
        logits = np.log(priors + 1e-8)
        topk = gumbel_top_k(logits, k, self.rng) if self.config.use_gumbel else np.argsort(priors)[-k:]
        for idx in topk:
            idx = int(idx)
            if idx >= n: continue
            child_b = builder.clone()
            if child_b.apply_action(valid_actions[idx]):
                child = MCTSNode(str(idx), [], None, node.depth+1)
                node.children[idx] = child
        node.is_expanded = True
        return value

    def _select_final(self, root, step_number):
        if not root.children: return root.valid_actions[0], {}
        indices = sorted(root.children.keys())
        counts = np.array([root.children[a].visit_count for a in indices], dtype=np.float64)
        temp = self.config.temperature
        if step_number >= self.config.temperature_drop_step: temp = 0.01
        if temp < 0.01: sel = int(np.argmax(counts))
        else:
            probs = counts ** (1.0/temp)
            probs = probs/probs.sum() if probs.sum()>0 else np.ones_like(probs)/len(probs)
            sel = int(self.rng.choice(len(indices), p=probs))
        return root.valid_actions[indices[sel]], {"visits": counts.tolist()}
