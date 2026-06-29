import pandas as pd
from src.inference_service.model_loader import model_loader
from src.common.config import settings

# df = pd.read_csv("/app/data/raw/scoring.csv")
df = pd.read_csv(settings.scoring_data_path)

preds = model_loader.model.predict(df)

df["prediction"] = preds

# df.to_csv("/app/data/raw/scoring_with_preds.csv", index=False)
df.to_csv(settings.scoring_output_path, index=False)

print("Batch inference completed")