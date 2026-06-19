import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

class ModelTrainer:
    def __init__(self, X_train_scaled, y_train):
        self.X_train_scaled = X_train_scaled
        self.y_train = y_train
        
        self.base_dir = Path(__file__).resolve().parent.parent
        
        self.model_save_path = self.base_dir / "student_performance_model.keras"

    def build_model(self):
        """Constructs and compiles the neural network."""
        input_dim = self.X_train_scaled.shape[1]
        
        model = Sequential()
        model.add(Dense(units=64, activation='relu', input_shape=(input_dim,)))
        model.add(Dense(units=32, activation='relu'))
        model.add(Dense(units=1, activation='linear'))
        model.compile(
            optimizer='adam', 
            loss='mean_squared_error', 
            metrics=['r2_score'] 
        )
        
        return model

    def initiate_training(self):
        """Builds, trains, and saves the model."""
        model = self.build_model()
        model.summary()

        print("\n--- Starting Model Training ---")
        history = model.fit(
            self.X_train_scaled, 
            self.y_train, 
            validation_split=0.2, 
            epochs=50, 
            batch_size=62,
            verbose=1
        )

        print(f"\n--- Saving Model ---")
        print(f"Model saved to: {self.model_save_path}")
        model.save(self.model_save_path)

        return history

if __name__ == "__main__":
    from data_ingestion import DataIngestion
    from data_preprocessing import DataPreprocessing

    print("Step 1: Ingesting Data...")
    data_loader = DataIngestion("Student_Performance.csv")
    raw_df = data_loader.ingestion()

    print("\nStep 2: Preprocessing Data...")
    preprocessor = DataPreprocessing(raw_df)
    X_train_s, X_test_s, y_train, y_test = preprocessor.initiate_preprocessing()

    print("\nStep 3: Training Model...")
    trainer = ModelTrainer(X_train_scaled=X_train_s, y_train=y_train)
    training_history = trainer.initiate_training()
    
    print("\n✅ End-to-End Pipeline Executed Successfully!")