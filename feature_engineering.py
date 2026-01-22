def create_features(df):
    df = df.copy()

    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month

    df = df.drop(columns=["time"])

    df = df.ffill()  # instead of fillna(method="ffill")



    return df
