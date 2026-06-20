import pandas as pd
import os

class DataIngestion:
    def __init__(self, filename):
        current_script_path = os.path.abspath(__file__)
        
        self.base_dir = os.path.dirname(os.path.dirname(current_script_path))
        
        self.file_path = os.path.join(self.base_dir, "data", filename)

    def ingestion(self):
        print(f"Reading data from: {self.file_path}")
        df = pd.read_csv(self.file_path)
        
        return df

if __name__ == "__main__":
    data_loader = DataIngestion("Student_Performance.csv")
    
    df = data_loader.ingestion()
    
    # Verify it worked
    print(df.columns)
    print(df.head())