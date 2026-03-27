import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier

MODEL_PATH = "model_xgboost.pt"
TEST_THRESHOLD = 0.75

LAG_COLS = [
    "temperature", "humidity", "pressure", "wind_speed",
    "wind_gust", "cloudcover", "visibility", "precipitation", "feels_like"
]

def load_model(path=MODEL_PATH):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    mdl = XGBClassifier()
    mdl.load_model(bytearray(artifact["booster_raw"]))
    return mdl, artifact["threshold"], artifact["feature_names"]

def build_features(
    feature_names,
    temperature, humidity, pressure, wind_speed, wind_gust,
    cloudcover, visibility, precipitation, feels_like,
    temp_min, temp_max, hour, month
):
    base = dict(
        temperature=temperature,
        humidity=humidity,
        pressure=pressure,
        wind_speed=wind_speed,
        wind_gust=wind_gust,
        cloudcover=cloudcover,
        visibility=visibility,
        precipitation=precipitation,
        feels_like=feels_like
    )

    row = {**base, "temp_min": temp_min, "temp_max": temp_max}

    for col in LAG_COLS:
        for lag in [1, 2, 3, 6, 12]:
            row[f"{col}_lag{lag}"] = base[col]

    row.update({
        "rolling_rain_30m": precipitation * 6,
        "rolling_rain_1h": precipitation * 12,
        "rolling_rain_3h": precipitation * 36,
        "rolling_humidity_30m": humidity,
        "rolling_humidity_1h": humidity,
        "rolling_cloud_30m": cloudcover,
        "rolling_cloud_1h": cloudcover,
        "rolling_pressure_1h": pressure,
        "rolling_wind_1h": wind_speed,
        "rolling_temp_std_1h": 0.0,
        "rolling_pressure_std_1h": 0.0,
        "hour": hour,
        "dayofweek": 0,
        "month": month,
        "is_weekend": 0,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    })

    return pd.DataFrame([row])[feature_names]

def predict_one(model, feature_names, case, threshold):
    X = build_features(
        feature_names=feature_names,
        temperature=case["temperature"],
        humidity=case["humidity"],
        pressure=case["pressure"],
        wind_speed=case["wind_speed"],
        wind_gust=case["wind_gust"],
        cloudcover=case["cloudcover"],
        visibility=case["visibility"],
        precipitation=case["precipitation"],
        feels_like=case["feels_like"],
        temp_min=case["temp_min"],
        temp_max=case["temp_max"],
        hour=case["hour"],
        month=case["month"],
    )
    prob = float(model.predict_proba(X)[:, 1][0])
    pred = int(prob >= threshold)
    return prob, pred

def main():
    model, artifact_threshold, feature_names = load_model()

    print(f"Loaded model with artifact threshold = {artifact_threshold:.2f}")
    print(f"Testing with custom threshold      = {TEST_THRESHOLD:.2f}")
    print("-" * 90)

    test_cases = [
        {
            "case_name": "TC01_nang_dep",
            "temperature": 32, "humidity": 55, "pressure": 1012,
            "wind_speed": 2, "wind_gust": 4, "cloudcover": 10,
            "visibility": 10000, "precipitation": 0.0, "feels_like": 34,
            "temp_min": 28, "temp_max": 35, "hour": 13, "month": 3,
            "expected": 0
        },
        {
            "case_name": "TC02_dem_kho_rao",
            "temperature": 27, "humidity": 65, "pressure": 1010,
            "wind_speed": 1, "wind_gust": 2, "cloudcover": 20,
            "visibility": 10000, "precipitation": 0.0, "feels_like": 28,
            "temp_min": 26, "temp_max": 30, "hour": 22, "month": 3,
            "expected": 0
        },
        {
            "case_name": "TC03_nhieu_may_chua_mua",
            "temperature": 30, "humidity": 80, "pressure": 1008,
            "wind_speed": 3, "wind_gust": 6, "cloudcover": 75,
            "visibility": 8000, "precipitation": 0.0, "feels_like": 34,
            "temp_min": 28, "temp_max": 32, "hour": 16, "month": 6,
            "expected": 0
        },
        {
            "case_name": "TC04_am_cao_ap_thap",
            "temperature": 29, "humidity": 88, "pressure": 1005,
            "wind_speed": 4, "wind_gust": 7, "cloudcover": 85,
            "visibility": 6000, "precipitation": 0.0, "feels_like": 33,
            "temp_min": 27, "temp_max": 31, "hour": 17, "month": 7,
            "expected": 0
        },
        {
            "case_name": "TC05_vua_mua_xong",
            "temperature": 27, "humidity": 95, "pressure": 1002,
            "wind_speed": 6, "wind_gust": 10, "cloudcover": 100,
            "visibility": 3000, "precipitation": 1.5, "feels_like": 30,
            "temp_min": 26, "temp_max": 29, "hour": 18, "month": 7,
            "expected": 1
        },
        {
            "case_name": "TC06_mua_lon",
            "temperature": 26, "humidity": 98, "pressure": 998,
            "wind_speed": 10, "wind_gust": 18, "cloudcover": 100,
            "visibility": 2000, "precipitation": 5.0, "feels_like": 29,
            "temp_min": 25, "temp_max": 28, "hour": 19, "month": 8,
            "expected": 1
        },
        {
            "case_name": "TC07_mua_nhe_troi_thoang",
            "temperature": 31, "humidity": 70, "pressure": 1009,
            "wind_speed": 2, "wind_gust": 4, "cloudcover": 40,
            "visibility": 9000, "precipitation": 0.3, "feels_like": 34,
            "temp_min": 29, "temp_max": 33, "hour": 15, "month": 5,
            "expected": 0
        },
        {
            "case_name": "TC08_khong_mua_nhung_xau",
            "temperature": 28, "humidity": 92, "pressure": 1003,
            "wind_speed": 5, "wind_gust": 9, "cloudcover": 95,
            "visibility": 5000, "precipitation": 0.0, "feels_like": 32,
            "temp_min": 27, "temp_max": 30, "hour": 17, "month": 9,
            "expected": 0
        },
    ]

    rows = []
    for case in test_cases:
        prob_artifact, pred_artifact = predict_one(
            model, feature_names, case, artifact_threshold
        )
        prob_test, pred_test = predict_one(
            model, feature_names, case, TEST_THRESHOLD
        )

        rows.append({
            "case_name": case["case_name"],
            "expected": case["expected"],
            "prob": round(prob_test, 6),
            "artifact_threshold": round(artifact_threshold, 4),
            "pred_artifact_threshold": pred_artifact,
            "test_threshold": TEST_THRESHOLD,
            "pred_test_threshold": pred_test,
            "match_expected_at_075": int(pred_test == case["expected"]),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    acc_075 = df["match_expected_at_075"].mean()
    print("-" * 90)
    print(f"Accuracy on these manual test cases @ {TEST_THRESHOLD:.2f}: {acc_075:.2%}")

    out_path = "batch_test_results_threshold_075.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved results to: {out_path}")

if __name__ == "__main__":
    main()