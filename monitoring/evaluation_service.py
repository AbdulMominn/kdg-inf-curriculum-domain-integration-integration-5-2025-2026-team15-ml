# File: monitoring/evaluation_service.py
import os
import sys
import time
import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import random
import requests
import wandb

# Adjust path so src can be imported
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Configuration
TICTACTOE_URL = os.getenv("TICTACTOE_URL", "http://tictactoe-backend:8000")
AI_MCTS_URL = os.getenv("AI_MCTS_URL", "http://ai-service:8000")
AI_MCTS_MOVE_PATH = os.getenv("AI_MCTS_MOVE_PATH", "/v1/move")
ML_API_URL = os.getenv("ML_API_URL", "http://ml-service:8000")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "tictactoe-eval")
WANDB_RUN_NAME = os.getenv("WANDB_RUN_NAME", f"comprehensive-eval-{datetime.now().strftime('%Y%m%d_%H%M%S')}")
MAX_GAMES = int(os.getenv("EVAL_MAX_GAMES", "30"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "./reports"))
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_board(board) -> List[List[str]]:
    """Normalize board representation"""
    out = []
    for r in range(3):
        row = []
        for c in range(3):
            try:
                cell = board[r][c]
            except Exception:
                cell = ""
            if cell is None:
                cell = ""
            row.append(str(cell).strip().upper())
        out.append(row)
    return out


def check_winner(board: List[List[str]]) -> Optional[str]:
    """Check for winner or draw"""
    lines = []
    lines.extend(board)
    lines.extend([[board[r][c] for r in range(3)] for c in range(3)])
    lines.append([board[i][i] for i in range(3)])
    lines.append([board[i][2 - i] for i in range(3)])

    for line in lines:
        if all(cell == "X" for cell in line):
            return "X"
        if all(cell == "O" for cell in line):
            return "O"

    if all(cell in ("X", "O") for row in board for cell in row):
        return "DRAW"
    return None


def apply_move(board: List[List[str]], move: List[int], mark: str) -> None:
    """Apply a move to the board"""
    r, c = int(move[0]), int(move[1])
    board[r][c] = mark


def request_mcts_move(board: List[List[str]], turn: str, skill: str) -> Dict[str, Any]:
    """Request move from MCTS AI service"""
    url = AI_MCTS_URL.rstrip("/") + AI_MCTS_MOVE_PATH
    payload = {"board": board, "mark": turn, "skill": skill}
    start_time = time.time()
    res = requests.post(url, json=payload, timeout=10)
    res.raise_for_status()
    response_time = time.time() - start_time
    data = res.json()
    data["response_time"] = response_time
    return data


def call_ml_predict(board: List[List[str]], turn: str) -> Optional[Dict]:
    """Call ML service for win probability and suggested move"""
    try:
        url = f"{ML_API_URL}/api/v1/predict/winprob"
        start_time = time.time()
        res = requests.post(url, json={"board": board, "turn": turn}, timeout=10)
        res.raise_for_status()
        response_time = time.time() - start_time
        data = res.json()
        data["response_time"] = response_time
        return data
    except Exception as e:
        print(f" ML API failed: {e}")
        return None

def call_ml_policy(board: List[List[str]]) -> Optional[Dict]:
    """Call ML service for policy (best move)"""
    try:
        url = f"{ML_API_URL}/api/v1/predict/policy"
        start_time = time.time()
        res = requests.post(url, json={"board": board, "turn": "X"}, timeout=10)
        res.raise_for_status()
        response_time = time.time() - start_time
        data = res.json()
        data["response_time"] = response_time
        return data
    except Exception as e:
        print(f" ML Policy API failed: {e}")
        return None

def play_game(player_x: str, player_o: str, x_skill: str = "medium", o_skill: str = "medium") -> Dict[str, Any]:
    """
    Play a complete game between two players
    player_x, player_o: "mcts", "ml", or "human"
    Returns game statistics
    """
    board = [["", "", ""], ["", "", ""], ["", "", ""]]
    turn = "X"
    moves_history = []
    step = 0

    while step < 9:
        winner = check_winner(board)
        if winner:
            break

        current_player = player_x if turn == "X" else player_o
        skill = x_skill if turn == "X" else o_skill

        move_data = {
            "step": step,
            "turn": turn,
            "player_type": current_player,
            "board_state": json.dumps([[c for c in row] for row in board])
        }

        # Get ML prediction for current state
        ml_pred = call_ml_predict(board, turn)
        if ml_pred:
            move_data["ml_x_winprob"] = ml_pred.get("X_wins", 0)
            move_data["ml_o_winprob"] = ml_pred.get("O_wins", 0)
            move_data["ml_draw_prob"] = ml_pred.get("draw", 0)
            move_data["ml_response_time"] = ml_pred.get("response_time", 0)

        # Get move based on player type
        try:
            if current_player == "mcts":
                mcts_resp = request_mcts_move(board, turn, skill)
                row = mcts_resp.get("row") if "row" in mcts_resp else mcts_resp.get("r")
                col = mcts_resp.get("col") if "col" in mcts_resp else mcts_resp.get("c")
                stats = mcts_resp.get("stats", {})

                move_data["row"] = int(row)
                move_data["col"] = int(col)
                move_data["mcts_value"] = stats.get("value") or stats.get("win_prob") or 0
                move_data["mcts_simulations"] = stats.get("simulations", 0)
                move_data["mcts_response_time"] = mcts_resp.get("response_time", 0)


            elif current_player == "ml":
                ml_policy = call_ml_policy(board)
                if ml_policy and "best_move" in ml_policy:
                    move_data["row"] = ml_policy["best_move"]["row"]
                    move_data["col"] = ml_policy["best_move"]["col"]
                    move_data["ml_confidence"] = ml_policy.get("confidence", 0)
                else:
                    found = False
                    for r in range(3):
                        for c in range(3):
                            if board[r][c] == "":
                                move_data["row"] = r
                                move_data["col"] = c
                                found = True
                                break
                        if found:
                            break
                    if not found:
                        raise ValueError("No empty cells")
            else:  # human or random
                # Random move for simulation
                empty_cells = [(r, c) for r in range(3) for c in range(3) if board[r][c] == ""]
                if not empty_cells:
                    break
                import random
                r, c = random.choice(empty_cells)
                move_data["row"] = r
                move_data["col"] = c

            apply_move(board, [move_data["row"], move_data["col"]], turn)
            moves_history.append(move_data)

        except Exception as e:
            print(f"Move failed: {e}")
            break

        turn = "O" if turn == "X" else "X"
        step += 1

    final_winner = check_winner(board)

    return {
        "player_x": player_x,
        "player_o": player_o,
        "winner": final_winner,
        "moves": moves_history,
        "total_moves": len(moves_history)
    }


def main():
    """Main evaluation service"""
    mode = "online" if os.getenv("WANDB_API_KEY") else "offline"
    wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME, reinit=True, mode=mode)

    wandb.config.update({
        "tictactoe_url": TICTACTOE_URL,
        "ai_mcts_url": AI_MCTS_URL,
        "ml_api_url": ML_API_URL,
        "max_games": MAX_GAMES
    })

    matchups = [
        ("mcts", "ml"),  # MCTS vs ML
        ("ml", "mcts"),  # ML vs MCTS
        ("mcts", "mcts"),  # MCTS vs MCTS
        ("ml", "ml"),  # ML vs ML
    ]

    all_games = []
    summary_stats = {
        "mcts_wins": 0,
        "ml_wins": 0,
        "draws": 0,
        "mcts_avg_response_time": [],
        "ml_avg_response_time": [],
        "mcts_moves_by_skill": {"easy": [], "medium": [], "hard": []},
        "ml_winprob_accuracy": []
    }

    game_idx = 0
    GAMES_PER_MATCHUP = MAX_GAMES // len(matchups)  # e.g., 10 // 4 = 2 games per matchup

    for player_x, player_o in matchups:
        for game_num in range(GAMES_PER_MATCHUP):
            # Random skill for each MCTS player
            skills = ["easy", "medium", "hard"]
            x_skill = random.choice(skills) if player_x == "mcts" else "medium"
            o_skill = random.choice(skills) if player_o == "mcts" else "medium"

            print(
                f"🎮 Game {game_idx + 1}/{MAX_GAMES}: {player_x}({x_skill}) vs {player_o}({o_skill}) - Matchup {game_num + 1}/{GAMES_PER_MATCHUP}")

            game_result = play_game(player_x, player_o, x_skill, o_skill)
            all_games.append(game_result)

            # Update summary stats
            winner = game_result["winner"]
            if winner == "DRAW":
                summary_stats["draws"] += 1
            elif winner is None:
                # Game incomplete or error
                summary_stats["draws"] += 1  # Count as draw for stats
            elif (winner == "X" and player_x == "mcts") or (winner == "O" and player_o == "mcts"):
                summary_stats["mcts_wins"] += 1
            elif (winner == "X" and player_x == "ml") or (winner == "O" and player_o == "ml"):
                summary_stats["ml_wins"] += 1

            # Log detailed move analysis
            for move in game_result["moves"]:
                log_data = {
                    "game_id": game_idx,
                    "step": move["step"],
                    "turn": move["turn"],
                    "player_type": move["player_type"],
                    "move_row": move["row"],
                    "move_col": move["col"],
                }

                if "mcts_value" in move:
                    log_data["MCTS/value"] = move["mcts_value"]
                    log_data["MCTS/response_time"] = move.get("mcts_response_time", 0)
                    summary_stats["mcts_avg_response_time"].append(move.get("mcts_response_time", 0))

                if "ml_x_winprob" in move:
                    log_data["ML/X_winprob"] = move["ml_x_winprob"]
                    log_data["ML/O_winprob"] = move["ml_o_winprob"]
                    log_data["ML/draw_prob"] = move["ml_draw_prob"]
                    log_data["ML/response_time"] = move.get("ml_response_time", 0)
                    summary_stats["ml_avg_response_time"].append(move.get("ml_response_time", 0))

                wandb.log(log_data)

            # Log game outcome
            wandb.log({
                f"game_{game_idx}/winner": winner,
                f"game_{game_idx}/total_moves": game_result["total_moves"],
                f"game_{game_idx}/matchup": f"{player_x} vs {player_o}"
            })

            game_idx += 1
            time.sleep(0.2)

    # Calculate and log summary statistics
    total_games = len(all_games)
    wandb.log({
        "summary/total_games": total_games,
        "summary/mcts_win_rate": summary_stats["mcts_wins"] / total_games if total_games > 0 else 0,
        "summary/ml_win_rate": summary_stats["ml_wins"] / total_games if total_games > 0 else 0,
        "summary/draw_rate": summary_stats["draws"] / total_games if total_games > 0 else 0,
        "summary/mcts_avg_response_time": sum(summary_stats["mcts_avg_response_time"]) / len(
            summary_stats["mcts_avg_response_time"]) if summary_stats["mcts_avg_response_time"] else 0,
        "summary/ml_avg_response_time": sum(summary_stats["ml_avg_response_time"]) / len(
            summary_stats["ml_avg_response_time"]) if summary_stats["ml_avg_response_time"] else 0,
    })

    # Save detailed CSV report
    csv_path = REPORTS_DIR / f"evaluation_comprehensive_{int(time.time())}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["game_id", "player_x", "player_o", "winner", "total_moves", "move_details"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, game in enumerate(all_games):
            writer.writerow({
                "game_id": idx,
                "player_x": game["player_x"],
                "player_o": game["player_o"],
                "winner": game["winner"],
                "total_moves": game["total_moves"],
                "move_details": json.dumps(game["moves"])
            })

    print(f"📊 Report saved to {csv_path}")
    wandb.save(str(csv_path))
    wandb.finish()

    print(f"\n✅ Evaluation complete!")
    print(
        f"MCTS wins: {summary_stats['mcts_wins']}, ML wins: {summary_stats['ml_wins']}, Draws: {summary_stats['draws']}")


if __name__ == "__main__":
    main()
