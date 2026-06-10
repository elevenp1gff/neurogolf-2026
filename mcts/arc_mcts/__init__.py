"""
Neurosymbolic MCTS Engine for ARC-AGI ONNX Generation

An AlphaZero-style Monte Carlo Tree Search engine that discovers
ONNX computational graphs solving Abstraction and Reasoning Corpus tasks.
"""

__version__ = "0.1.0"

from arc_mcts.grid_encoder import GridEncoder
from arc_mcts.onnx_builder import ONNXGraphBuilder, ONNXAction, ActionRegistry
from arc_mcts.mcts_core import MCTSConfig, MCTSNode, NeuralGuidedMCTS
from arc_mcts.value_network import LightGBMValueNetwork
from arc_mcts.policy_network import PolicyNetwork
from arc_mcts.her_trainer import HERTrainer
from arc_mcts.macro_actions import MacroActionMiner, MacroAction
from arc_mcts.curriculum import CurriculumTrainer
from arc_mcts.arc_env import ARCEnvironment

try:
    from arc_mcts.value_network import SiameseValueNetwork
except ImportError:
    SiameseValueNetwork = None

__all__ = [
    "GridEncoder",
    "ONNXGraphBuilder", "ONNXAction", "ActionRegistry",
    "MCTSConfig", "MCTSNode", "NeuralGuidedMCTS",
    "LightGBMValueNetwork",
    "PolicyNetwork",
    "HERTrainer",
    "MacroActionMiner", "MacroAction",
    "CurriculumTrainer",
    "ARCEnvironment",
]
