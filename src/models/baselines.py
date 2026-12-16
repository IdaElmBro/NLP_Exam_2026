"""
This script defines the 2 primary baselines and the frozen embeddings, and returns the predicted probabilities of deception. 
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from params import (EMBED_MODEL, EMBED_MAX_SEQ_LEN, ENCODE_BATCH_SIZE, LR_MAX_ITER,
                    TFIDF_MIN_DF, POSITIVE_ID)




def run_frozen_lr(train_df, evals, seed):
    """Frozen sentence embeddings + logistic regression."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(EMBED_MODEL)
    encoder.max_seq_length = EMBED_MAX_SEQ_LEN

    def embed(df):
        return encoder.encode(df["statement"].tolist(), batch_size=ENCODE_BATCH_SIZE, normalize_embeddings=True)

    clf = LogisticRegression(max_iter=LR_MAX_ITER).fit(embed(train_df), train_df["label_id"])
    return {name: clf.predict_proba(embed(df))[:, POSITIVE_ID] for name, df in evals.items()}



def run_length_only(train_df, evals, seed):
    """logistic regression on word count alone."""
    def features(df):
        n = df["statement"].str.split().str.len().to_numpy()
        return np.column_stack([n, np.log1p(n)])

    clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(features(train_df), train_df["label_id"])
    return {name: clf.predict_proba(features(df))[:, POSITIVE_ID] for name, df in evals.items()}



def run_tfidf_lr(train_df, evals, seed):
    """logistic regression on TF-IDF unigrams (vocabulary only)."""
    clf = make_pipeline(TfidfVectorizer(min_df=TFIDF_MIN_DF), LogisticRegression(max_iter=LR_MAX_ITER))
    clf.fit(train_df["statement"], train_df["label_id"])
    return {name: clf.predict_proba(df["statement"])[:, POSITIVE_ID] for name, df in evals.items()}
