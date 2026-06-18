import numpy as np

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)


def create_dataset(
    dataset,
    window_size=12
):

    X = []
    y = []

    for i in range(
        window_size,
        len(dataset)
    ):

        X.append(
            dataset[
                i-window_size:i,
                0
            ]
        )

        y.append(
            dataset[i,0]
        )

    return (
        np.array(X),
        np.array(y)
    )


def run_lstm(
    scaled_data,
    scaler
):

    X, y = create_dataset(
        scaled_data,
        12
    )

    train_size = int(
        len(X) * 0.8
    )

    X_train = X[:train_size]
    X_test = X[train_size:]

    y_train = y[:train_size]
    y_test = y[train_size:]

    X_train = X_train.reshape(
        (
            X_train.shape[0],
            X_train.shape[1],
            1
        )
    )

    X_test = X_test.reshape(
        (
            X_test.shape[0],
            X_test.shape[1],
            1
        )
    )

    model = Sequential()

    model.add(
        LSTM(
            50,
            return_sequences=True,
            input_shape=(
                X_train.shape[1],
                1
            )
        )
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        LSTM(50)
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )

    prediction = model.predict(
        X_test,
        verbose=0
    )

    prediction = scaler.inverse_transform(
        prediction
    )

    y_test_real = scaler.inverse_transform(
        y_test.reshape(-1,1)
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_real,
            prediction
        )
    )

    mae = mean_absolute_error(
        y_test_real,
        prediction
    )

    mape = np.mean(
        np.abs(
            (
                y_test_real -
                prediction
            ) / y_test_real
        )
    ) * 100

    model.save(
        "lstm_model.h5"
    )

    return (
        prediction,
        y_test_real,
        rmse,
        mae,
        mape,
        history
    )