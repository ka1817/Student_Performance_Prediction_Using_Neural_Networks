import os
import joblib
import warnings
warnings.filterwarnings('ignore')
from src.data_ingestion import DataIngestion
from src.data_preprocessing import DataPreprocessing
from src.training import ModelTraining 

def main():
    print("===" * 15)
    print("  STUDENT PERFORMANCE PIPELINE STARTED")
    print("===" * 15)

    print("\n[Step 1/3] Ingesting Data...")
    data_loader = DataIngestion("Student_Performance.csv")
    raw_df = data_loader.ingestion()
    print(f"Data loaded successfully! Shape: {raw_df.shape}")

    print("\n[Step 2/3] Preprocessing and Splitting Data...")
    preprocessor = DataPreprocessing(raw_df)
    X_train, X_test, y_train, y_test = preprocessor.initiate_preprocessing()
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    print("\n[Step 3/3] Training Neural Network and Saving Pipeline...")
    trainer = ModelTraining(X_train, y_train)
    trained_pipeline = trainer.initiate_training()

    print("\n===" * 15)
    print("  PIPELINE VERIFICATION")
    print("===" * 15)
    
    pipeline_path = "model_pipeline.pkl"
    
    if os.path.exists(pipeline_path):
        print(f"Loading {pipeline_path} from disk...")
        loaded_pipeline = joblib.load(pipeline_path)
        
        print("Testing predictions on unseen test data...")
        sample_predictions = loaded_pipeline.predict(X_test[:5])
        
        print("\n--- Results ---")
        for i in range(5):
            predicted = sample_predictions[i]
            if hasattr(predicted, '__iter__'):
                predicted = predicted[0] 
                
            actual = y_test.iloc[i]
            print(f"Sample {i+1} | Predicted: {predicted:.2f} | Actual: {actual:.2f}")
    else:
        print("Error: model_pipeline.pkl not found. Training may have failed.")

if __name__ == "__main__":
    main()