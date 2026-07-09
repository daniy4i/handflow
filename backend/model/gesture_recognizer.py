from __future__ import annotations

from typing import List, Optional, Protocol, TypedDict, runtime_checkable


class GesturePrediction(TypedDict):
    word: str
    confidence: float
    type: str
    synonyms: List[str]
    category: str


@runtime_checkable
class GestureRecognizer(Protocol):
    """
    Interface every whole-word gesture classifier must satisfy.

    This is the seam between "how a gesture gets recognized from a single
    frame of hand landmarks" and everything downstream (temporal smoothing,
    the WebSocket contract, the word builder). To plug in a trained model
    later, implement this interface and swap the instantiation in
    predictor.py — nothing else needs to change.
    """

    is_trained: bool
    """False for rule-based/heuristic stubs, True for a real trained classifier."""

    def classify(self, landmarks_63: object) -> Optional[GesturePrediction]:
        """
        Classify a single frame of 21 hand landmarks (flattened to 63 x/y/z
        values). Return None if no supported gesture is confidently detected
        — recognizers should prefer silence over a wrong guess.
        """
        ...
