# python
from typing import Optional, Dict
import numpy as np
import pandas as pd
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

    def prepare_data(self, df: pd.DataFrame):
        X = []
        y = []
        for _, row in df.iterrows():
            board = self._parse_board(row['board_state_before'])
            player = 1 if row['player_mark'] == 'X' else -1
            if row['winner'] is None or pd.isna(row['winner']):
                outcome = 0
            elif (row['winner'] == 'X' and player == 1) or (row['winner'] == 'O' and player == -1):
                outcome = 1
            else:
                outcome = 0
            X.append(np.concatenate([board, [player]]))
            y.append(outcome)
        return np.array(X), np.array(y)

    def _parse_board(self, board_data) -> np.ndarray:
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
            Dense(128, activation='relu', input_shape=(10,)),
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
            auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0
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

    # Prediction helper used by API
    def predict_probs(self, board: list[list[str]], turn: str):
        if self.model is None:
            raise RuntimeError("Model not loaded. Train or provide model_path.")
        x = self._parse_board(board)
        player = 1 if (str(turn).upper() == 'X') else -1
        x = np.concatenate([x, [player]]).reshape(1, -1)
        p_current = float(self.model.predict(x, verbose=0).flatten()[0])
        # Interpret model output as probability current player wins.
        if player == 1:
            p_X = p_current
            p_O = 1.0 - p_current
        else:
            p_O = p_current
            p_X = 1.0 - p_current
        draw = max(0.0, 1.0 - (p_X + p_O))  # likely 0.0 given binary framing
        return {"X_wins": float(p_X), "O_wins": float(p_O), "draw": float(draw)}
