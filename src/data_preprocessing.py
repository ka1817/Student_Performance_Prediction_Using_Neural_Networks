import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataPreprocessing:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def initiate_preprocessing(self):
        self.df['Extracurricular Activities'] = self.df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

        X = self.df.drop('Performance Index', axis=1)
        y = self.df['Performance Index']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )


        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    from data_ingestion import DataIngestion

    data_loader = DataIngestion("Student_Performance.csv")
    raw_df = data_loader.ingestion()
    preprocessor = DataPreprocessing(raw_df)


    X_train, X_test, y_train, y_test = preprocessor.initiate_preprocessing()
    
    print("\n--- Pipeline Complete ---")
    print(f"X_train_scaled shape: {X_train.shape}")
    print(f"X_test_scaled shape: {X_test.shape}")