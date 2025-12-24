from pydantic import BaseModel

class PredictRequest(BaseModel):
    board: list[list[str]]
    turn: str = "X"

class PolicyResponse(BaseModel):
    probabilities: list[float]
    best_move: dict
    confidence: float

class WinProbResponse(BaseModel):
    X_wins: float
    O_wins: float
    draw: float
