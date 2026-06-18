import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from preprocessing import load_data, normalize_data
from lstm_model import run_lstm
from arima_model import run_arima

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Forex Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)

# =====================================
# CSS
# =====================================

st.markdown("""
<style>

div[data-testid="metric-container"]{
    background-color:#ffffff;
    border-radius:12px;
    padding:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.title("📈 Forex Prediction Dashboard (LSTM & ARIMA)")
st.write("Prediksi EUR/USD Menggunakan LSTM dan ARIMA")

# =====================================
# UPLOAD FILE
# =====================================

uploaded_file = st.file_uploader(
    "Upload Dataset EUR/USD",
    type=["csv"]
)

if uploaded_file is not None:

    # =====================================
    # LOAD DATA
    # =====================================

    df = load_data(uploaded_file)

    close_price = df["Price"].values

    # =====================================
    # NORMALISASI
    # =====================================

    scaled_data, scaler = normalize_data(
        close_price
    )

    # =====================================
    # LSTM
    # =====================================

    (
        lstm_prediction,
        lstm_actual,
        rmse_lstm,
        mae_lstm,
        mape_lstm,
        history
    ) = run_lstm(
        scaled_data,
        scaler
    )

    # =====================================
    # ARIMA
    # =====================================

    (
        arima_prediction,
        arima_actual,
        rmse_arima,
        mae_arima,
        mape_arima,
        best_order,
        best_aic,
        residuals
    ) = run_arima(
        close_price
    )

    # =====================================
    # KPI
    # =====================================

    last_price = close_price[-1]

    forecast_next = float(
        lstm_prediction[-1][0]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Last Price",
        f"{last_price:.4f}"
    )

    c2.metric(
        "RMSE LSTM",
        f"{rmse_lstm:.5f}"
    )

    c3.metric(
        "RMSE ARIMA",
        f"{rmse_arima:.5f}"
    )

    c4.metric(
        "Forecast Next Month",
        f"{forecast_next:.4f}"
    )

    # =====================================
    # FORECAST
    # =====================================

    st.subheader("Forecast Next Month")

    st.success(
        f"Prediksi EUR/USD bulan berikutnya berdasarkan model LSTM adalah {forecast_next:.4f}"
    )

    

   

    # =====================================
    # GRAFIK PREDIKSI
    # =====================================

    st.subheader(
        "Actual Price vs Prediction"
    )

    actual_plot = lstm_actual.flatten()
    lstm_plot = lstm_prediction.flatten()

    min_length = min(
        len(actual_plot),
        len(lstm_plot),
        len(arima_prediction)
    )

    actual_plot = actual_plot[-min_length:]
    lstm_plot = lstm_plot[-min_length:]
    arima_plot = arima_prediction[-min_length:]

    x_axis = list(range(min_length))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=actual_plot,
            mode="lines",
            name="Actual Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=lstm_plot,
            mode="lines",
            name="LSTM Prediction"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=arima_plot,
            mode="lines",
            name="ARIMA Prediction"
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=600,
        xaxis_title="Observation",
        yaxis_title="EUR/USD Price",
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    st.plotly_chart(
        fig,
        config={"responsive":True}
    )

    # =====================================
    # TRAINING LOSS
    # =====================================

    st.subheader(
        "LSTM Training vs Validation Loss"
    )

    loss_fig = go.Figure()

    loss_fig.add_trace(
        go.Scatter(
            y=history.history["loss"],
            mode="lines",
            name="Training LSTM"
        )
    )

    loss_fig.add_trace(
        go.Scatter(
            y=history.history["val_loss"],
            mode="lines",
            name="Validation Loss"
        )
    )

    loss_fig.update_layout(
        template="plotly_white",
        height=450,
        xaxis_title="Epoch",
        yaxis_title="Loss"
    )

    st.plotly_chart(
        loss_fig,
       config={"responsive":True}
    )

    # =====================================
    # RESIDUAL ARIMA
    # =====================================

    st.subheader(
        "ARIMA Residual Analysis"
    )

    residual_fig = go.Figure()

    residual_fig.add_trace(
        go.Scatter(
            x=list(range(len(residuals))),
            y=residuals,
            mode="lines+markers",
            name="Residual"
        )
    )

    residual_fig.update_layout(
        template="plotly_white",
        height=450,
        xaxis_title="Observation",
        yaxis_title="Residual"
    )

    st.plotly_chart(
        residual_fig,
        config={"responsive":True}
    )

    # =====================================
    # EVALUASI LSTM
    # =====================================

    st.subheader("Model Evaluation - LSTM")

    l1, l2, l3 = st.columns(3)

    l1.metric(
        "RMSE (LSTM)",
        f"{rmse_lstm:.5f}"
    )

    l2.metric(
        "MAE (LSTM)",
        f"{mae_lstm:.5f}"
    )

    l3.metric(
        "MAPE (LSTM)",
        f"{mape_lstm:.2f}%"
    )

    # =====================================
    # EVALUASI ARIMA
    # =====================================

    st.subheader("Model Evaluation - ARIMA")

    a1, a2, a3 = st.columns(3)

    a1.metric(
        "RMSE (ARIMA)",
        f"{rmse_arima:.5f}"
    )

    a2.metric(
        "MAE (ARIMA)",
        f"{mae_arima:.5f}"
    )

    a3.metric(
        "MAPE (ARIMA)",
        f"{mape_arima:.2f}%"
    )

    # =====================================
    # PERBANDINGAN
    # =====================================

    st.subheader("Perbandingan Model")

    comparison = pd.DataFrame({

        "Metric": [
            "RMSE",
            "MAE",
            "MAPE"
        ],

        "LSTM": [
            round(rmse_lstm, 5),
            round(mae_lstm, 5),
            round(mape_lstm, 2)
        ],

        "ARIMA": [
            round(rmse_arima, 5),
            round(mae_arima, 5),
            round(mape_arima, 2)
        ]

    })

    st.dataframe(
        comparison,
        width="stretch"
    )

    # =====================================
    # KESIMPULAN
    # =====================================

    st.subheader(
        "Kesimpulan Model"
    )

    if rmse_lstm < rmse_arima:

        st.success(
            f"""
LSTM memiliki performa lebih baik dibandingkan ARIMA.

RMSE LSTM  : {rmse_lstm:.5f}
RMSE ARIMA : {rmse_arima:.5f}

Model terbaik untuk prediksi EUR/USD adalah LSTM.
"""
        )

    else:

        st.success(
            f"""
ARIMA memiliki performa lebih baik dibandingkan LSTM.

RMSE ARIMA : {rmse_arima:.5f}
RMSE LSTM  : {rmse_lstm:.5f}

Model terbaik untuk prediksi EUR/USD adalah ARIMA.
"""
        )

    # =====================================
    # DATASET
    # =====================================

    st.subheader("Dataset Preview")

    st.write(
        f"Jumlah Data : {len(df)}"
    )

    st.dataframe(
        df,
        width="stretch"
    )

else:

    st.info(
        "Silakan upload file CSV EUR/USD terlebih dahulu."
    )