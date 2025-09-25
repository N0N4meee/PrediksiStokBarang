import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Prediksi Stok Barang", layout="centered")
st.title("📦 Prediksi Stok Barang")

uploaded_file = st.file_uploader("Unggah file CSV (harus ada kolom: date, sale, stock, price)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=['date'])
    df = df.sort_values('date')
    
    # Tren penjualan per bulan
    st.subheader("📅 Tren Penjualan Bulanan")
    monthly_trend = df.groupby(df['date'].dt.to_period('M'))['sale'].sum()
    fig, ax = plt.subplots()
    monthly_trend.plot(ax=ax, marker='o')
    ax.set_title("Total Penjualan per Bulan")
    ax.set_xlabel("Tahun-Bulan")
    ax.set_ylabel("Penjualan")
    st.pyplot(fig)

    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['year_month'] = df['date'].dt.to_period('M')

    df['prev_stock'] = df['stock'].shift(1)
    df['prev_sale'] = df['sale'].shift(1).fillna(0)
    df['stock_delta'] = df['stock'] - (df['prev_stock'] - df['prev_sale'])
    df['stock_added'] = df['stock_delta'].apply(lambda x: x if x > 0 else 0)

    df['running_stock'] = 0
    df.at[0, 'running_stock'] = df.at[0, 'stock']
    for i in range(1, len(df)):
        prev = df.at[i - 1, 'running_stock']
        sale = df.at[i, 'sale']
        added = df.at[i, 'stock_added']
        df.at[i, 'running_stock'] = max(prev - sale + added, 0)

    df_monthly = df.groupby(['year', 'month', 'year_month']).agg({
        'sale': 'sum',
        'running_stock': 'mean',
        'price': 'mean'
    }).reset_index().rename(columns={'running_stock': 'stock_mean'})

    df_monthly['sale_lag_1'] = df_monthly['sale'].shift(1)
    df_monthly['sale_lag_2'] = df_monthly['sale'].shift(2)
    df_monthly['stock_lag_1'] = df_monthly['stock_mean'].shift(1)
    df_monthly['price_lag_1'] = df_monthly['price'].shift(1)
    df_model = df_monthly.dropna().copy()

    X = df_model[['sale_lag_1', 'sale_lag_2', 'stock_lag_1', 'price_lag_1']]
    y = df_model['sale'].copy()
    
    st.subheader("📊 Evaluasi Semua Model")

    results = {}

    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X, y)
    lr_pred = lr_model.predict(X)
    results["Linear Regression"] = {
        "RMSE": np.sqrt(mean_squared_error(y, lr_pred)),
        "MAE": mean_absolute_error(y, lr_pred),
        "R2": r2_score(y, lr_pred),
        "y_pred": lr_pred
    }

    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X, y)
    rf_pred = rf_model.predict(X)
    results["Random Forest"] = {
        "RMSE": np.sqrt(mean_squared_error(y, rf_pred)),
        "MAE": mean_absolute_error(y, rf_pred),
        "R2": r2_score(y, rf_pred),
        "y_pred": rf_pred
    }

    # XGBoost
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    xgb_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=10
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_pred = xgb_model.predict(X)
    results["XGBoost"] = {
        "RMSE": np.sqrt(mean_squared_error(y, xgb_pred)),
        "MAE": mean_absolute_error(y, xgb_pred),
        "R2": r2_score(y, xgb_pred),
        "y_pred": xgb_pred
    }

    # Tabel evaluasi
    metrics_df = pd.DataFrame(results).T[["RMSE", "MAE", "R2"]]
    st.dataframe(metrics_df.style.format(precision=2), use_container_width=True)

    # Bar chart metrik
    st.subheader("📉 Visualisasi Perbandingan Metrik")
    for metric in ["RMSE", "MAE", "R2"]:
        fig, ax = plt.subplots()
        ax.bar(metrics_df.index, metrics_df[metric], color=['skyblue', 'orange', 'green'])
        ax.set_title(f"{metric} per Model")
        ax.set_ylabel(metric)
        st.pyplot(fig)

    st.subheader("🤖 Pilih Model Prediksi")
    model_option = st.selectbox("Pilih model yang ingin digunakan:", ["Random Forest", "Linear Regression", "XGBoost"])

    if model_option == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        y_pred = model.predict(X)

    elif model_option == "Linear Regression":
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)

    else:  # XGBoost
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=42,
            early_stopping_rounds=10
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred = model.predict(X)

    # Evaluasi model
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    st.subheader("📊 Evaluasi Model:")
    st.write(f"RMSE: {round(rmse, 2)}")
    st.write(f"MAE: {round(mae, 2)}")
    st.write(f"R² Score: {round(r2, 3)}")

    # Grafik Aktual vs Prediksi
    df_model_plot = df_model.copy()
    df_model_plot['predicted'] = y_pred
    df_model_plot['year_month_dt'] = df_model_plot['year_month'].dt.to_timestamp()

    st.subheader("📈 Grafik Aktual vs Prediksi")
    fig, ax = plt.subplots()
    ax.plot(df_model_plot['year_month_dt'], df_model_plot['sale'], marker='o', label='Aktual')
    ax.plot(df_model_plot['year_month_dt'], df_model_plot['predicted'], marker='x', label='Prediksi')
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Penjualan")
    ax.set_title(f"Aktual vs Prediksi ({model_option})")
    ax.legend()

    xticks = df_model_plot['year_month_dt'][::3]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticks.dt.strftime('%b %Y'), rotation=45)
    st.pyplot(fig)

    # Prediksi bulan berikutnya
    with st.sidebar.expander("🧠 Prediksi Bulan Berikutnya (Manual Input)", expanded=True):
        st.markdown("### Pilih Model untuk Prediksi Manual")
        manual_model_option = st.selectbox(
            "Model Prediksi Manual:",
            ["Random Forest", "Linear Regression", "XGBoost"],
            key="manual_model"
        )

        sale_lag_1 = st.number_input("Penjualan Bulan Sebelumnya", value=300, step=10, key="sale_lag_1_manual")
        sale_lag_2 = st.number_input("Penjualan Dua Bulan Sebelumnya", value=500, step=10, key="sale_lag_2_manual")
        stock_lag_1 = st.number_input("Rata-rata Stok Bulan Sebelumnya", value=1000, step=100, key="stock_lag_1_manual")
        price_lag_1 = st.number_input("Harga Rata-rata Bulan Sebelumnya", value=1.0, step=0.1, key="price_lag_1_manual")

        if st.button("🔮 Prediksi Sekarang (Manual)", key="predict_button_manual"):
            input_data = [[sale_lag_1, sale_lag_2, stock_lag_1, price_lag_1]]

            if manual_model_option == "Random Forest":
                manual_model = RandomForestRegressor(n_estimators=100, random_state=42)
                manual_model.fit(X, y)
            elif manual_model_option == "Linear Regression":
                manual_model = LinearRegression()
                manual_model.fit(X, y)
            else:
                manual_model = XGBRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    random_state=42,
                    early_stopping_rounds=10
                )
                manual_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

            pred_next = manual_model.predict(input_data)[0]
            st.success(f"Hasil Prediksi Bulan Berikutnya ({manual_model_option}): {round(pred_next)} unit")

