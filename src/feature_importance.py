import pickle
import pandas as pd

# Load trained model
with open("models/random_forest.pkl", "rb") as f:
    pipeline = pickle.load(f)

# Extract components
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

# Get feature names
num_features = preprocessor.transformers_[0][2]
cat_features = preprocessor.transformers_[1][2]

cat_encoder = preprocessor.transformers_[1][1]
cat_feature_names = cat_encoder.get_feature_names_out(cat_features)

feature_names = list(num_features) + list(cat_feature_names)

# Feature importance
importances = model.feature_importances_

df_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nTOP FEATURE IMPORTANCE:")
print(df_importance.head(10))

# Save report
df_importance.to_csv("docs/feature_importance.csv", index=False)
