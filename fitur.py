from sklearn.base import BaseEstimator, TransformerMixin

KOLOM_OUTLIER = ["lead_time", "avg_price_per_room"]


class Praproses(BaseEstimator, TransformerMixin):
    """Batasi outlier (metode IQR), lalu tambah 3 fitur baru."""

    def fit(self, X, y=None):
        self.batas_ = {}
        for k in KOLOM_OUTLIER:
            q1, q3 = X[k].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.batas_[k] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self

    def transform(self, X):
        X = X.copy()
        for k, (bawah, atas) in self.batas_.items():
            X[k] = X[k].clip(bawah, atas)
        X["total_malam"] = X["no_of_weekend_nights"] + X["no_of_week_nights"]
        X["total_tamu"] = X["no_of_adults"] + X["no_of_children"]
        X["harga_per_tamu"] = X["avg_price_per_room"] / X["total_tamu"].clip(lower=1)
        return X
