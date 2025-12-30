# python
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import mlflow
import mlflow.keras


class PolicyModel:
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        if model_path:
            try:
                self.model = load_model(model_path)
            except Exception:
                # If load fails, keep None (training can build a new one)
                self.model = None

    def _normalize_to_perspective(self, board: np.ndarray, player_mark: str) -> np.ndarray:
        normalized = np.zeros(9, dtype=np.float32)
        for i in range(9):
            if board[i] == 1.0:  # X
                normalized[i] = 1.0 if player_mark == 'X' else -1.0
            elif board[i] == -1.0:  # O
                normalized[i] = 1.0 if player_mark == 'O' else -1.0
        return normalized

    # For PolicyModel - Use MCTS policy distribution
    def prepare_data(self, df: pd.DataFrame):
        X = []
        y = []
        for _, row in df.iterrows():
            board = self._parse_board(row['board_state_before'])
            player_mark = row['player_mark']
            normalized = self._normalize_to_perspective(board, player_mark)
            
            # Use the actual move made (from MCTS)
            move_idx = int(row['row_position']) * 3 + int(row['col_position'])
            
            X.append(normalized)
            y.append(move_idx)

        return np.array(X), np.array(y)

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
            Dense(9, activation='softmax')
        ])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def train(self, parquet_path: str, epochs: int = 50, batch_size: int = 32):
        experiment_name = "policy_imitation"
        mlflow.set_experiment(experiment_name)
        df = pd.read_parquet(parquet_path)
        X, y = self.prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = self.build_model()
        with mlflow.start_run(run_name="policy_training"):
            mlflow.log_params({
                "epochs": epochs,
                "batch_size": batch_size,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "model_type": "policy_imitation"
            })
            history = self.model.fit(X_train, y_train, validation_data=(X_test, y_test),
                                     epochs=epochs, batch_size=batch_size, verbose=1)
            test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
            mlflow.log_metrics({
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "final_train_loss": history.history['loss'][-1],
                "final_train_accuracy": history.history['accuracy'][-1]
            })
            model_path = "data/models/policy_model.h5"
            self.model.save(model_path)
            mlflow.keras.log_model(self.model, "model")
        return test_acc

    def predict_probs(self, board: list[list[str]], turn: str):
        if self.model is None:
            raise RuntimeError("Model not loaded. Train or provide model_path.")

        raw_board = self._parse_board(board)
        normalized = self._normalize_to_perspective(raw_board, turn)

        probs = self.model.predict(normalized.reshape(1, -1), verbose=0).flatten()
        return probs

    def predict_move(self, board: list[list[str]], turn: str):
        probs = self.predict_probs(board, turn)
        idx = int(np.argmax(probs))
        return (idx // 3, idx % 3)
