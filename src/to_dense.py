"""Conversion to dense arrays when required by a model."""


def to_dense(X):
    """Convert sparse arrays to dense format; leave other arrays unchanged."""
    return X.toarray() if hasattr(X, "toarray") else X
