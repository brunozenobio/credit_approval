import polars as pl
def create_features(X):
    if isinstance(X, pl.DataFrame):
        return X.with_columns(
            (
                pl.col("Loan Amount") *
                pl.col("Loan interest Rate") /
                pl.col("Person Income")
            ).alias("Interest Burden")
        )

    # permutation_importance entrega pandas; el pipeline debe aceptar ambos.
    X = X.copy()
    X["Interest Burden"] = (
        X["Loan Amount"] * X["Loan interest Rate"] / X["Person Income"]
    )
    return X