# main_train.py

from models.train_pipeline import TrainingPipeline

if __name__ == "__main__":
    pipeline = TrainingPipeline(data_path="data/raw")
    pipeline.run()
