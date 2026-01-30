import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def load_and_preprocess_data(csv_path):
    # Auto-detect separator (comma or tab)
    df = pd.read_csv(csv_path, sep=None, engine='python')

    # Clean column names
    df.columns = (
        df.columns
        .str.replace('\ufeff', '', regex=False)
        .str.strip()
        .str.lower()
    )

    if 'price' not in df.columns:
        raise ValueError(f"price column not found. Columns: {df.columns.tolist()}")

    X = df.drop(columns=['price'])
    y = df['price']

    numeric_features = ['area', 'bedrooms', 'bathrooms', 'age']
    categorical_features = ['location', 'property_type']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    return X, y, preprocessor
