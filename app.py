import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier
import gradio as gr

# ============================================================
# 1. Load model
# ============================================================
MODEL_PATH = "model_xgboost.pt"

def load_model(path=MODEL_PATH):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    mdl = XGBClassifier()
    mdl.load_model(bytearray(artifact["booster_raw"]))
    return mdl, artifact["threshold"], artifact["feature_names"]

model, THRESHOLD, FEATURE_NAMES = load_model()
print(f"Model loaded — {len(FEATURE_NAMES)} features, threshold={THRESHOLD}")

# ============================================================
# 2. Prediction
# ============================================================
LAG_COLS = [
    "temperature", "humidity", "pressure", "wind_speed",
    "wind_gust", "cloudcover", "visibility", "precipitation", "feels_like"
]

def predict(temperature, humidity, pressure, wind_speed, wind_gust,
            cloudcover, visibility, precipitation, feels_like,
            temp_min, temp_max, hour, month):

    base = dict(temperature=temperature, humidity=humidity, pressure=pressure,
                wind_speed=wind_speed, wind_gust=wind_gust, cloudcover=cloudcover,
                visibility=visibility, precipitation=precipitation, feels_like=feels_like)

    row = {**base, "temp_min": temp_min, "temp_max": temp_max}

    # Lag features
    for col in LAG_COLS:
        for lag in [1, 2, 3, 6, 12]:
            row[f"{col}_lag{lag}"] = base[col]

    # Rolling & time features
    row.update({
        "rolling_rain_30m": precipitation * 6, "rolling_rain_1h": precipitation * 12,
        "rolling_rain_3h": precipitation * 36,
        "rolling_humidity_30m": humidity, "rolling_humidity_1h": humidity,
        "rolling_cloud_30m": cloudcover, "rolling_cloud_1h": cloudcover,
        "rolling_pressure_1h": pressure, "rolling_wind_1h": wind_speed,
        "rolling_temp_std_1h": 0.0, "rolling_pressure_std_1h": 0.0,
        "hour": hour, "dayofweek": 0, "month": month, "is_weekend": 0,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    })

    X = pd.DataFrame([row])[FEATURE_NAMES]
    prob = float(model.predict_proba(X)[:, 1][0])
    rain = prob >= THRESHOLD

    # Build result HTML
    icon  = "🌧️" if rain else "☀️"
    label = f"CÓ KHẢ NĂNG MƯA trong 30 phút tới ({prob:.1%})" if rain else  f"ÍT KHẢ NĂNG MƯA trong 30 phút tới ({prob:.1%})"
    clr   = "#dc3545" if rain else "#198754"
    bar_c = "#dc3545" if prob >= 0.6 else "#198754"
    pct   = int(prob * 100)

    return f"""
<div style="font-family:system-ui,sans-serif;max-width:480px;margin:auto">
  <div style="text-align:center;padding:24px 16px;border-radius:14px;
              background:{clr}12;border:2px solid {clr}40;margin-bottom:18px">
    <div style="font-size:48px">{icon}</div>
    <div style="font-size:20px;font-weight:700;color:{clr};margin-top:6px">{label}</div>
  </div>
  <div style="background:#f8f9fa;border-radius:10px;padding:14px 18px;margin-bottom:14px">
    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
      <span style="font-weight:600;color:#333">Xác suất mưa</span>
      <span style="font-weight:700;color:{bar_c};font-size:17px">{prob:.1%}</span>
    </div>
    <div style="background:#dee2e6;border-radius:6px;height:12px;overflow:hidden">
      <div style="width:{pct}%;height:100%;border-radius:6px;
                  background:{bar_c};transition:width .4s"></div>
    </div>
    <div style="display:flex;justify-content:space-between;margin-top:4px;
                font-size:11px;color:#999">
      <span>0%</span>
      <span style="color:{clr};font-weight:600">Ngưỡng {THRESHOLD:.0%}</span>
      <span>100%</span>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
    <div style="background:#e8f4fd;padding:10px;border-radius:8px;text-align:center">
      <div style="font-size:11px;color:#666">🌡️ Nhiệt độ</div>
      <div style="font-size:16px;font-weight:700;color:#1a1a1a">{temperature}°C</div>
    </div>
    <div style="background:#e8fde8;padding:10px;border-radius:8px;text-align:center">
      <div style="font-size:11px;color:#666">💧 Độ ẩm</div>
      <div style="font-size:16px;font-weight:700;color:#1a1a1a">{humidity}%</div>
    </div>
    <div style="background:#fef3e2;padding:10px;border-radius:8px;text-align:center">
      <div style="font-size:11px;color:#666">🌬️ Gió</div>
      <div style="font-size:16px;font-weight:700;color:#1a1a1a">{wind_speed} m/s</div>
    </div>
    <div style="background:#f0e8fd;padding:10px;border-radius:8px;text-align:center">
      <div style="font-size:11px;color:#666">🌧️ Lượng mưa</div>
      <div style="font-size:16px;font-weight:700;color:#1a1a1a">{precipitation} mm</div>
    </div>
  </div>
</div>"""

# ============================================================
# 3. Gradio UI
# ============================================================
with gr.Blocks(
    title="Dự đoán mưa Hà Nội",
    theme=gr.themes.Soft(),
    css="footer{display:none!important}"
) as demo:

    gr.Markdown("# 🌦️ Dự đoán mưa Hà Nội - 30 phút tới\n"
                "XGBoost · 400 trees · 75 features · ~48K bản ghi huấn luyện")

    with gr.Row():
        with gr.Column(scale=1, min_width=340):
            with gr.Group():
                gr.Markdown("### 🌡️ Nhiệt độ")
                with gr.Row():
                    temperature = gr.Number(label="Hiện tại (°C)",  value=30.0)
                    feels_like  = gr.Number(label="Cảm giác (°C)",  value=33.0)
                with gr.Row():
                    temp_min = gr.Number(label="Thấp nhất (°C)", value=28.0)
                    temp_max = gr.Number(label="Cao nhất (°C)",  value=35.0)

            with gr.Group():
                gr.Markdown("### 💧 Độ ẩm & Mưa")
                humidity      = gr.Slider(0, 100, value=75, step=1, label="Độ ẩm (%)")
                cloudcover    = gr.Slider(0, 100, value=60, step=1, label="Mây che phủ (%)")
                precipitation = gr.Number(label="Lượng mưa gần nhất (mm)", value=0.0)

            with gr.Group():
                gr.Markdown("### 🌬️ Gió & Khí quyển")
                with gr.Row():
                    wind_speed = gr.Number(label="Tốc độ gió (m/s)", value=3.0)
                    wind_gust  = gr.Number(label="Gió giật (m/s)",   value=5.0)
                with gr.Row():
                    pressure   = gr.Number(label="Áp suất (hPa)",  value=1008.0)
                    visibility = gr.Number(label="Tầm nhìn (m)",   value=10000.0)

            with gr.Group():
                gr.Markdown("### 🕐 Thời gian")
                with gr.Row():
                    hour  = gr.Slider(0, 23, value=14, step=1, label="Giờ")
                    month = gr.Slider(1, 12, value=7,  step=1, label="Tháng")

            predict_btn = gr.Button("⚡ Dự đoán ngay", variant="primary", size="lg")

        with gr.Column(scale=1, min_width=340):
            result = gr.HTML(
                '<div style="display:flex;align-items:center;justify-content:center;'
                'height:100%;min-height:420px;color:#aaa;font-size:15px">'
                'Nhập thông số bên trái rồi nhấn <b>Dự đoán ngay</b></div>')

    predict_btn.click(
        predict,
        inputs=[temperature, humidity, pressure, wind_speed, wind_gust,
                cloudcover, visibility, precipitation, feels_like,
                temp_min, temp_max, hour, month],
        outputs=result,
    )

demo.launch()
