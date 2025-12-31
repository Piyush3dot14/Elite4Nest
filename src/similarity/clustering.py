from sklearn.cluster import AgglomerativeClustering

def cluster_trials(embeddings, n_clusters=50):
    model = AgglomerativeClustering(n_clusters=n_clusters)
    return model.fit_predict(embeddings)
