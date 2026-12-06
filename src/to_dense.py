"""HistGradientBoosting does not accept the sparse output of OneHotEncoder,
so the pipeline converts it to a normal array first.

Keep this function in its own module: the saved model refers to src.to_dense.to_dense.
"""


def to_dense(X):
    """Return X as a dense array; arrays that are already dense are left as they are."""
    return X.toarray() if hasattr(X, "toarray") else X
