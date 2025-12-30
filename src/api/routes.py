# python
from fastapi import APIRouter, HTTPException
from src.api.schemas import PredictRequest, PolicyResponse, WinProbResponse
from fastapi import Request
from fastapi.responses import StreamingResponse
import io
import json

router = APIRouter()

@router.post("/predict/batch")
def batch_predict(boards: list[PredictRequest], request: Request):
    """Batch prediction for multiple board states"""
    policy_model = request.app.state.policy_model
    winprob_model = request.app.state.winprob_model

    results = []
    for board_req in boards:
        # Pass turn parameter
        policy_pred = policy_model.predict_probs(board_req.board, board_req.turn)
        winprob_pred = winprob_model.predict_probs(board_req.board, board_req.turn)

        results.append({
            "board": board_req.board,
            "turn": board_req.turn,
            "policy": policy_pred.tolist(),
            "win_probability": winprob_pred
        })

    return {"predictions": results, "count": len(results)}


@router.post("/predict/export")
def export_predictions(boards: list[PredictRequest], request: Request):
    """Export predictions as CSV for admin analysis"""
    import csv

    policy_model = request.app.state.policy_model
    winprob_model = request.app.state.winprob_model

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        'board_state', 'turn', 'best_move', 'confidence',
        'win_prob_current', 'win_prob_opponent'
    ])

    for board_req in boards:
        # Pass turn parameter to both methods
        move = policy_model.predict_move(board_req.board, board_req.turn)
        probs = policy_model.predict_probs(board_req.board, board_req.turn)
        winprob = winprob_model.predict_probs(board_req.board, board_req.turn)

        turn_up = str(board_req.turn).upper()
        if turn_up == "X":
            win_prob_current = float(winprob.get("X_wins", 0.0))
            win_prob_opponent = float(winprob.get("O_wins", 0.0))
        else:
            win_prob_current = float(winprob.get("O_wins", 0.0))
            win_prob_opponent = float(winprob.get("X_wins", 0.0))

        writer.writerow([
            json.dumps(board_req.board),
            board_req.turn,
            f"{move[0]},{move[1]}",
            float(max(probs)),
            win_prob_current,
            win_prob_opponent
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"}
    )



@router.post("/predict/policy", response_model=PolicyResponse)
def predict_policy(req: PredictRequest, request: Request):
    """Predict best move policy"""
    try:
        model = request.app.state.policy_model
        if model is None:
            raise RuntimeError("Policy model not loaded")
        probs = model.predict_probs(req.board, req.turn)
        move = model.predict_move(req.board, req.turn)

        return PolicyResponse(
            probabilities=probs.tolist(),
            best_move={"row": move[0], "col": move[1]},
            confidence=float(max(probs))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/winprob", response_model=WinProbResponse)
def predict_winprob(req: PredictRequest, request: Request):
    """Predict win probabilities"""
    try:
        model = request.app.state.winprob_model
        if model is None:
            raise RuntimeError("Win probability model not loaded")
        probs = model.predict_probs(req.board, req.turn)

        return WinProbResponse(**probs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
