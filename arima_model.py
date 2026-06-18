import numpy as np

from statsmodels.tsa.arima.model import ARIMA

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)


# =====================================
# CARI MODEL TERBAIK
# =====================================

def find_best_arima(train):

    best_aic = float("inf")
    best_order = None
    best_model = None

    for p in range(1, 8):

        for d in [1]:

            for q in range(0, 8):

                try:

                    model = ARIMA(
                        train,
                        order=(p, d, q)
                    )

                    result = model.fit()

                    if result.aic < best_aic:

                        best_aic = result.aic
                        best_order = (p, d, q)
                        best_model = result

                except:
                    continue

    return (
        best_model,
        best_order,
        best_aic
    )


# =====================================
# RUN ARIMA
# =====================================

def run_arima(series):

    train_size = int(
        len(series) * 0.8
    )

    train = series[:train_size]

    test = series[train_size:]

    (
        best_model,
        best_order,
        best_aic
    ) = find_best_arima(
        train
    )

    print(
        f"Best ARIMA Order : {best_order}"
    )

    print(
        f"Best AIC : {best_aic:.4f}"
    )

    # =====================================
    # FORECAST
    # =====================================

    forecast = best_model.predict(
    start=train_size,
    end=len(series)-1
    )

    forecast = np.array(
        forecast
    )

    # =====================================
    # METRIK
    # =====================================

    rmse = np.sqrt(
        mean_squared_error(
            test,
            forecast
        )
    )

    mae = mean_absolute_error(
        test,
        forecast
    )

    mape = np.mean(
        np.abs(
            (test - forecast)
            / test
        )
    ) * 100

    # =====================================
    # RESIDUAL
    # =====================================

    residuals = (
        test -
        forecast
    )

    return (

        forecast,

        test,

        rmse,

        mae,

        mape,

        best_order,

        best_aic,

        residuals

    )