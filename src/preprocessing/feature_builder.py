import numpy as np

def build_features(text_embeddings, categorical, numerical):
    return np.hstack([text_embeddings, categorical, numerical])
