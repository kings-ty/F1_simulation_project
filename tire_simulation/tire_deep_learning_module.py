import fastf1
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input, Conv1D, MaxPooling1D, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

class TireDeepLearningPredictor:
    def __init__(self):
        self.telemetry_sequences = None
        self.targets = None
        self.metadata = None
        self.scalers = {}
        self.models = {}
        self.predictions = {}

    def create_telemetry_sequences(self, session, laps_data, sequence_length=50, max_laps_per_driver=8):
        """Create telemetry sequences from F1 session data"""
        print(f"🔬 Creating telemetry sequences (length={sequence_length})...")

        sequences = []
        targets = []
        metadata = []

        # Focus on top drivers for quality data
        top_drivers = ['VER', 'LEC', 'PER', 'SAI', 'RUS']

        for driver in top_drivers:
            driver_laps = laps_data[laps_data['Driver'] == driver].head(max_laps_per_driver)

            for idx, (_, lap) in enumerate(driver_laps.iterrows()):
                try:
                    telemetry = lap.get_telemetry()

                    if len(telemetry) < sequence_length:
                        continue

                    # Sample telemetry uniformly
                    indices = np.linspace(0, len(telemetry)-1, sequence_length, dtype=int)
                    sampled_telemetry = telemetry.iloc[indices]

                    # Extract key features
                    features = []
                    for _, row in sampled_telemetry.iterrows():
                        feature_row = [
                            row.get('Speed', 0),
                            row.get('Throttle', 0) / 100.0,  # Normalize 0-1
                            row.get('Brake', 0),
                            row.get('RPM', 8000) / 15000.0,  # Normalize
                            row.get('nGear', 4) / 8.0,       # Normalize
                            float(row.get('DRS', 0))
                        ]
                        features.append(feature_row)

                    sequences.append(features)
                    targets.append(lap['LapTime'].total_seconds())

                    metadata.append({
                        'Driver': driver,
                        'LapNumber': lap['LapNumber'],
                        'Compound': lap['Compound'],
                        'TyreLife': lap.get('TyreLife', 1)
                    })

                except Exception as e:
                    continue

        self.telemetry_sequences = np.array(sequences)
        self.targets = np.array(targets)
        self.metadata = pd.DataFrame(metadata)

        print(f"✅ Created {len(sequences)} sequences | Shape: {self.telemetry_sequences.shape}")
        return len(sequences)

    def prepare_data(self):
        """Prepare and scale data for training"""
        print("🔧 Preparing data...")

        # Scale telemetry sequences
        scaler_telemetry = StandardScaler()
        original_shape = self.telemetry_sequences.shape
        sequences_reshaped = self.telemetry_sequences.reshape(-1, original_shape[-1])
        sequences_scaled = scaler_telemetry.fit_transform(sequences_reshaped)
        self.telemetry_sequences_scaled = sequences_scaled.reshape(original_shape)

        # Prepare metadata features
        le_driver = LabelEncoder()
        le_compound = LabelEncoder()

        metadata_features = self.metadata.copy()
        metadata_features['Driver_encoded'] = le_driver.fit_transform(metadata_features['Driver'])
        metadata_features['Compound_encoded'] = le_compound.fit_transform(metadata_features['Compound'])

        metadata_numeric = metadata_features[['Driver_encoded', 'LapNumber', 'Compound_encoded', 'TyreLife']].values

        # Scale metadata
        scaler_metadata = StandardScaler()
        self.metadata_scaled = scaler_metadata.fit_transform(metadata_numeric)

        # Store scalers
        self.scalers = {
            'telemetry': scaler_telemetry,
            'metadata': scaler_metadata,
            'driver': le_driver,
            'compound': le_compound
        }

        print("✅ Data prepared and scaled")
        return True

    def create_lstm_model(self, sequence_length, n_features, metadata_features):
        """Create LSTM model"""
        telemetry_input = Input(shape=(sequence_length, n_features), name='telemetry_input')
        lstm1 = LSTM(64, return_sequences=True)(telemetry_input)
        lstm1 = Dropout(0.3)(lstm1)
        lstm2 = LSTM(32, return_sequences=False)(lstm1)
        lstm2 = Dropout(0.3)(lstm2)

        metadata_input = Input(shape=(metadata_features,), name='metadata_input')
        dense_meta = Dense(16, activation='relu')(metadata_input)

        combined = Concatenate()([lstm2, dense_meta])
        dense1 = Dense(32, activation='relu')(combined)
        dense1 = Dropout(0.2)(dense1)
        output = Dense(1, activation='linear')(dense1)

        model = Model(inputs=[telemetry_input, metadata_input], outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

        return model

    def create_gru_model(self, sequence_length, n_features, metadata_features):
        """Create GRU model"""
        telemetry_input = Input(shape=(sequence_length, n_features), name='telemetry_input')
        gru1 = GRU(64, return_sequences=True)(telemetry_input)
        gru1 = Dropout(0.3)(gru1)
        gru2 = GRU(32)(gru1)
        gru2 = Dropout(0.3)(gru2)

        metadata_input = Input(shape=(metadata_features,), name='metadata_input')
        dense_meta = Dense(16, activation='relu')(metadata_input)

        combined = Concatenate()([gru2, dense_meta])
        dense1 = Dense(32, activation='relu')(combined)
        output = Dense(1, activation='linear')(dense1)

        model = Model(inputs=[telemetry_input, metadata_input], outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

        return model

    def create_cnn_lstm_model(self, sequence_length, n_features, metadata_features):
        """Create CNN-LSTM hybrid model"""
        telemetry_input = Input(shape=(sequence_length, n_features), name='telemetry_input')

        conv1 = Conv1D(filters=32, kernel_size=3, activation='relu')(telemetry_input)
        conv1 = MaxPooling1D(pool_size=2)(conv1)
        conv2 = Conv1D(filters=16, kernel_size=3, activation='relu')(conv1)

        lstm1 = LSTM(32, return_sequences=True)(conv2)
        lstm1 = Dropout(0.3)(lstm1)
        lstm2 = LSTM(16)(lstm1)

        metadata_input = Input(shape=(metadata_features,), name='metadata_input')
        dense_meta = Dense(8, activation='relu')(metadata_input)

        combined = Concatenate()([lstm2, dense_meta])
        dense1 = Dense(16, activation='relu')(combined)
        output = Dense(1, activation='linear')(dense1)

        model = Model(inputs=[telemetry_input, metadata_input], outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

        return model

    def train_models(self, test_size=0.2, epochs=30):
        """Train all deep learning models"""
        print("🚀 Training Deep Learning Models...")

        # Split data
        n_samples = len(self.telemetry_sequences_scaled)
        n_train = int(n_samples * (1 - test_size))

        X_telem_train = self.telemetry_sequences_scaled[:n_train]
        X_telem_test = self.telemetry_sequences_scaled[n_train:]
        X_meta_train = self.metadata_scaled[:n_train]
        X_meta_test = self.metadata_scaled[n_train:]
        y_train = self.targets[:n_train]
        y_test = self.targets[n_train:]

        sequence_length = X_telem_train.shape[1]
        n_features = X_telem_train.shape[2]
        metadata_features = X_meta_train.shape[1]

        # Callbacks
        early_stopping = EarlyStopping(patience=8, restore_best_weights=True)
        lr_scheduler = ReduceLROnPlateau(patience=4, factor=0.5)

        model_configs = {
            'LSTM': self.create_lstm_model,
            'GRU': self.create_gru_model,
            'CNN-LSTM': self.create_cnn_lstm_model
        }

        # Train each model
        for name, create_model_func in model_configs.items():
            print(f"\n📈 Training {name} Model...")

            model = create_model_func(sequence_length, n_features, metadata_features)

            history = model.fit(
                [X_telem_train, X_meta_train], y_train,
                validation_data=([X_telem_test, X_meta_test], y_test),
                epochs=epochs,
                batch_size=16,
                callbacks=[early_stopping, lr_scheduler],
                verbose=0
            )

            # Make predictions
            y_pred = model.predict([X_telem_test, X_meta_test], verbose=0).flatten()

            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            self.models[name] = model
            self.predictions[name] = {
                'y_true': y_test,
                'y_pred': y_pred,
                'metrics': {
                    'MSE': mse,
                    'RMSE': rmse,
                    'MAE': mae,
                    'R²': r2
                }
            }

            print(f"   {name} - RMSE: {rmse:.3f}s, MAE: {mae:.3f}s, R²: {r2:.3f}")

        print("\n✅ All models trained successfully!")
        return self.predictions

    def get_best_predictions(self):
        """Get predictions from the best performing model"""
        if not self.predictions:
            return None

        # Find best model by R² score
        best_model_name = max(self.predictions.keys(),
                             key=lambda k: self.predictions[k]['metrics']['R²'])

        best_predictions = self.predictions[best_model_name]

        print(f"🏆 Best Model: {best_model_name}")
        print(f"   R² Score: {best_predictions['metrics']['R²']:.3f}")
        print(f"   RMSE: {best_predictions['metrics']['RMSE']:.3f}s")

        return {
            'model_name': best_model_name,
            'y_true': best_predictions['y_true'],
            'y_pred': best_predictions['y_pred'],
            'metrics': best_predictions['metrics']
        }

    def run_prediction_pipeline(self, session, laps_data):
        """Complete prediction pipeline"""
        print("🤖 Running Deep Learning Prediction Pipeline...")

        # Create sequences
        n_sequences = self.create_telemetry_sequences(session, laps_data)

        if n_sequences < 10:
            print("❌ Not enough telemetry sequences created")
            return None

        # Prepare data
        self.prepare_data()

        # Train models
        self.train_models()

        # Get best predictions
        best_result = self.get_best_predictions()

        return best_result

    def create_prediction_dataframe(self, best_result):
        """Create DataFrame compatible with tire_simulation_comparison.py"""
        if best_result is None:
            return None

        # Create DataFrame matching the format expected by the comparison module
        n_predictions = len(best_result['y_pred'])

        # Use metadata from test set
        test_indices = range(len(self.targets) - n_predictions, len(self.targets))
        test_metadata = self.metadata.iloc[test_indices].reset_index(drop=True)

        prediction_df = pd.DataFrame({
            'Driver': test_metadata['Driver'],
            'LapNumber': test_metadata['LapNumber'],
            'LapTime_seconds': best_result['y_pred'],
            'Compound': test_metadata['Compound'],
            'TyreLife': test_metadata['TyreLife']
        })

        return prediction_df