
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_data(path):

    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df["Price"] = (
        df["Price"]
        .astype(str)
        .str.replace(",", "")
        .astype(float)
    )

    return df


def normalize_data(data):

    scaler = MinMaxScaler(
        feature_range=(0,1)
    )

    scaled = scaler.fit_transform(
        data.reshape(-1,1)
    )

    return scaled, scaler