# python
from typing import Optional, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import mlflow
import mlflow.keras


class WinProbModel:
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        if model_path:
            try:
                self.model = load_model(model_path)
            except Exception:
                self.model = None

    def _normalize_to_perspective(self, board: np.ndarray, player_mark: str) -> np.ndarray:
        normalized = np.zeros(9, dtype=np.float32)
        for i in range(9):
            if board[i] == 1.0:  # X
                normalized[i] = 1.0 if player_mark == 'X' else -1.0
            elif board[i] == -1.0:  # O
                normalized[i] = 1.0 if player_mark == 'O' else -1.0
        return normalized

    # For WinProbModel - Fix prepare_data method
    def prepare_data(self, df: pd.DataFrame):
        X, y = [], []
        
        print(f"\n🔍 Analyzing training data...")
        print(f"Total rows: {len(df)}")
        print(f"Available columns: {list(df.columns)[:10]}...")  # Show first 10
        
        # Check if we have MCTS evaluation data
        has_q_value = 'best_q_value' in df.columns
        print(f"Has MCTS Q-values: {has_q_value}")
        
        if has_q_value:
            q_values = df['best_q_value'].dropna()
            print(f"Q-value stats: min={q_values.min():.3f}, max={q_values.max():.3f}, mean={q_values.mean():.3f}")
            print(f"Rows with Q-values: {len(q_values)}/{len(df)}")
        
        skipped = 0
        for _, row in df.iterrows():
            board = self._parse_board(row['board_state_before'])
            player_mark = row['player_mark']
            normalized = self._normalize_to_perspective(board, player_mark)

            # CRITICAL FIX: Use MCTS Q-value instead of game winner
            if has_q_value and not pd.isna(row['best_q_value']):
                # Q-value represents win probability from current player's perspective
                outcome = float(row['best_q_value'])
                # Clip to valid probability range
                outcome = max(0.0, min(1.0, outcome))
            else:
                # Fallback to game outcome (suboptimal but better than skipping)
                if row['winner'] is None or pd.isna(row['winner']):
                    outcome = 0.5
                elif row['winner'] == player_mark:
                    outcome = 1.0
                else:
                    outcome = 0.0
                skipped += 1

            X.append(normalized)
            y.append(outcome)
        
        print(f"✓ Prepared {len(X)} training samples")
        if skipped > 0:
            print(f"⚠ {skipped}/{len(df)} rows used game outcome fallback (no Q-value)")
        
        y_array = np.array(y)
        print(f"Label distribution:")
        print(f"  Win (0.7-1.0): {(y_array > 0.7).sum()}")
        print(f"  Balanced (0.3-0.7): {((y_array >= 0.3) & (y_array <= 0.7)).sum()}")
        print(f"  Loss (0.0-0.3): {(y_array < 0.3).sum()}")
        
        return np.array(X), y_array

    def _parse_board(self, board_data) -> np.ndarray:
        # If it's a string representation, parse it
        if isinstance(board_data, str):
            import re
            # Extract X, O, or empty cells from string like "[[ ,  ,  ], [ , X,  ], [ ,  ,  ]]"
            cells = re.findall(r'[XO]|\s,', board_data.replace('[', '').replace(']', ''))
            board = []
            for cell in cells:
                cell = cell.strip().strip(',')
                if cell == 'X':
                    board.append(1.0)
                elif cell == 'O':
                    board.append(-1.0)
                else:
                    board.append(0.0)
            return np.array(board[:9], dtype=np.float32)
        
        # Original parsing logic
        if isinstance(board_data, np.ndarray):
            board = board_data.flatten()
        else:
            board = np.array(board_data).flatten()
        
        numeric = np.zeros(9, dtype=np.float32)
        for i in range(min(len(board), 9)):
            cell = board[i]
            while isinstance(cell, (np.ndarray, list)) and len(cell) > 0:
                cell = cell[0]
            cell_str = str(cell).strip().upper()
            if cell_str == 'X':
                numeric[i] = 1.0
            elif cell_str == 'O':
                numeric[i] = -1.0
        return numeric

    def build_model(self):
        model = Sequential([
            Dense(128, activation='relu', input_shape=(9,)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model

    def train(self, parquet_path: str, epochs: int = 50, batch_size: int = 32):
        experiment_name = "winprob_prediction"
        mlflow.set_experiment(experiment_name)
        df = pd.read_parquet(parquet_path)
        X, y = self.prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = self.build_model()
        with mlflow.start_run(run_name="winprob_training"):
            mlflow.log_params({
                "epochs": epochs,
                "batch_size": batch_size,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "model_type": "win_probability"
            })
            history = self.model.fit(X_train, y_train, validation_data=(X_test, y_test),
                                     epochs=epochs, batch_size=batch_size, verbose=1)
            test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
            y_pred_proba = self.model.predict(X_test, verbose=0).flatten()
            from sklearn.metrics import roc_auc_score
            binary_mask = (y_test == 0.0) | (y_test == 1.0)
            if binary_mask.sum() > 0 and len(np.unique(y_test[binary_mask])) > 1:
                auc = roc_auc_score(y_test[binary_mask], y_pred_proba[binary_mask])
            else:
                auc = 0.0
            mlflow.log_metrics({
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "test_auc": auc,
                "final_train_loss": history.history['loss'][-1],
                "final_train_accuracy": history.history['accuracy'][-1]
            })
            model_path = "data/models/winprob_model.h5"
            self.model.save(model_path)
            mlflow.keras.log_model(self.model, "model")
        return test_acc, auc

    def predict_probs(self, board: list[list[str]], turn: str):
        if self.model is None:
            raise RuntimeError("Model not loaded.")

        raw_board = self._parse_board(board)
        normalized = self._normalize_to_perspective(raw_board, turn)
        p_current = float(self.model.predict(normalized.reshape(1, -1), verbose=0)[0][0])

        if turn.upper() == 'X':
            return {"X_wins": p_current, "O_wins": 1.0 - p_current, "draw": 0.0}
        else:
            return {"X_wins": 1.0 - p_current, "O_wins": p_current, "draw": 0.0}