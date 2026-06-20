import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasRegressor
import warnings
warnings.filterwarnings('ignore')

class ModelTraining:
    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        # Automatically determine input dimension from the training data
        self.input_dim = X_train.shape[1]

    def build_model(self):
        """Builds and compiles the Keras Sequential model."""
        model = Sequential()
        model.add(Dense(units=64, activation='relu', input_shape=(self.input_dim,)))
        model.add(Dense(units=32, activation='relu'))
        model.add(Dense(units=1, activation='linear'))
        
        model.compile(
            optimizer='adam', 
            loss='mean_squared_error', 
            metrics=['r2_score'] 
        )
        return model

    def initiate_training(self):
        """Wraps the model, builds the pipeline, trains, and saves it."""
        print("\n--- Building Single Pipeline ---")
        
        keras_estimator = KerasRegressor(
           model=self.build_model(), # <--- ADD PARENTHESES HERE
           epochs=50,
           batch_size=62,
           validation_split=0.2,
           verbose=1
)

        pipeline = Pipeline(steps=[
            ('scaler', StandardScaler()),
            ('model', keras_estimator)
        ])

        print("\n--- Starting Model Training ---")
        pipeline.fit(self.X_train, self.y_train)

        # 4. Save the unified pipeline to the main folder
        current_script_path = os.path.abspath(__file__)
        base_dir = os.path.dirname(os.path.dirname(current_script_path))
        save_path = os.path.join(base_dir, "model_pipeline.pkl")
        
        joblib.dump(pipeline, save_path)
        print(f"\n--- Pipeline successfully saved as a single file at: {save_path} ---")

        return pipeline

if __name__ == "__main__":
    from data_ingestion import DataIngestion
    from data_preprocessing import DataPreprocessing

    # 1. Ingest Data
    data_loader = DataIngestion("Student_Performance.csv")
    raw_df = data_loader.ingestion()
    
    # 2. Preprocess & Split Data
    preprocessor = DataPreprocessing(raw_df)
    X_train, X_test, y_train, y_test = preprocessor.initiate_preprocessing()
    
    # 3. Train & Save Pipeline
    trainer = ModelTraining(X_train, y_train)
    trained_pipeline = trainer.initiate_training()
    
    # Verify the pipeline works for inference
    print("\n--- Testing Pipeline Prediction ---")
    sample_predictions = trained_pipeline.predict(X_test[:5])
    print(f"Predictions for first 5 test samples:\n{sample_predictions}")