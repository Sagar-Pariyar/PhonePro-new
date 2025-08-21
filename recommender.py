# recommender.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def apply_weights(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Apply feature weights to dataframe columns."""
    weighted_df = df.copy()
    for feature, weight in weights.items():
        if feature in weighted_df.columns:
            weighted_df[feature] = weighted_df[feature] * weight
    return weighted_df


def recommend_phone(input_df_scaled: pd.DataFrame, df: pd.DataFrame,
                    df_original: pd.DataFrame, features: list, weights: dict,
                    target: str = "model") -> str:
    """
    Recommend the most similar phone given input features.
    
    Args:
        input_df_scaled (DataFrame): Preprocessed and scaled user input.
        df (DataFrame): Processed dataset (numeric + encoded).
        df_original (DataFrame): Original dataset (for output).
        features (list): List of feature names.
        weights (dict): Feature weight mapping.
        target (str): Target column name (default 'model').
    
    Returns:
        str: Suggested phone model.
    """
    # Filter dataset by brand
    brand = input_df_scaled["brand_name"].iloc[0]
    filtered_df = df[df["brand_name"] == brand]

    if filtered_df.empty:
        return None

    # Apply weights
    df_features_weighted = apply_weights(filtered_df[features], weights)
    input_features_weighted = apply_weights(input_df_scaled[features], weights)

    # Compute similarity
    similarity_scores = cosine_similarity(input_features_weighted, df_features_weighted)
    most_similar_index = similarity_scores.argmax()
    suggested_model = filtered_df.iloc[most_similar_index][target]

    return suggested_model
