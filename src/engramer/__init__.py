"""N-gram memory for Hugging Face generation."""

from .adapter import EngramAdapter
from .gate import ConfidenceGate
from .heads import BytePredictor, LogisticHead
from .intermediate import intermediate_memory
from .projection import SemanticProjection, mine_hard_negatives
from .retrieval import MiniLMEncoder, PromptIndex
from .semantic import Scope, SemanticGate, SemanticIndex
from .ssd import OnlineMemory, SSDMemory

__all__ = [
    "BytePredictor",
    "ConfidenceGate",
    "EngramAdapter",
    "LogisticHead",
    "MiniLMEncoder",
    "OnlineMemory",
    "PromptIndex",
    "SSDMemory",
    "Scope",
    "SemanticGate",
    "SemanticIndex",
    "SemanticProjection",
    "intermediate_memory",
    "mine_hard_negatives",
]

__version__ = "0.04"
