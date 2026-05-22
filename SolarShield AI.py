import flet as ft
import numpy as np
from sklearn.ensemble import RandomForestClassifier


# --- ЛОГИКА ИИ ---
def train_model():
    np.random.seed(42)
    n = 15000

    solar_flux = np.random.normal(150, 50, n)
    kp_index = np.random.uniform(0, 9, n)
    wind_speed = np.random.normal(400, 150, n)
    bz = np.random.uniform(-20, 10, n)
    density = np.random.normal(5, 10, n)

    score = (kp_index * 20) + (wind_speed * 0.05) - (bz * 15) + (density * 2)
    score += np.random.normal(0, 15, n)
    storm = (score > 200).astype(int)

    X = np.column_stack([solar_flux, kp_index, wind_speed, bz, density])

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=20,
        random_state=42
    )
    model.fit(X, storm)
    return model


model = train_model()


# --- ИНТЕРФЕЙС ПРИЛОЖЕНИЯ (FLET) ---
def main(page: ft.Page):
    page.title = "SolarShield AI"
    page.window_width = 450
    page.window_height = 850
    page.theme_mode = ft.ThemeMode.DARK
    page.scroll = ft.ScrollMode.AUTO
    page.vertical_alignment = "start"

    # Ползунки
    flux_slider = ft.Slider(min=50, max=400, value=150, divisions=35, label="{value}")
    kp_slider = ft.Slider(min=0, max=9, value=4, divisions=9, label="{value}")
    speed_slider = ft.Slider(min=300, max=1000, value=400, divisions=70, label="{value} км/с")
    bz_slider = ft.Slider(min=-50, max=20, value=0, divisions=70, label="{value} нТл")
    density_slider = ft.Slider(min=0, max=100, value=5, divisions=100, label="{value}")

    result_status = ft.Text("Система готова к анализу", size=22, weight=ft.FontWeight.BOLD)
    result_prob = ft.Text("Риск: --%", size=18)

    # Все отступы заменены на чистые числа
    status_card = ft.Container(
        content=ft.Column(
            [result_status, result_prob],
            alignment="center",
            horizontal_alignment="center"
        ),
        margin=10,
        padding=20,
        bgcolor="#2d3139",
        border_radius=15
    )

    def analyze_click(e):
        X_input = [[
            flux_slider.value,
            kp_slider.value,
            speed_slider.value,
            bz_slider.value,
            density_slider.value
        ]]

        prob = model.predict_proba(X_input)[0][1] * 100
        result_prob.value = f"Вероятность шторма: {prob:.1f}%"

        if prob >= 75:
            result_status.value = "CRITICAL 🔴"
            status_card.bgcolor = "#b71c1c"
        elif prob >= 40:
            result_status.value = "WARNING 🟡"
            status_card.bgcolor = "#ffa000"
        else:
            result_status.value = "STABLE 🟢"
            status_card.bgcolor = "#1b5e20"

        page.update()

    # Кнопка без системных объектов выравнивания
    analyze_btn = ft.Container(
        content=ft.Row(
            [ft.Text("Запустить анализ", size=16, color="white", weight=ft.FontWeight.BOLD)],
            alignment="center"
        ),
        bgcolor="#2196f3",
        padding=12,
        border_radius=10,
        width=250,
        on_click=analyze_click
    )

    page.add(
        # Заменили ft.margin.all на простое число 15
        ft.Container(
            content=ft.Text("🛡️ SolarShield AI", size=28, weight=ft.FontWeight.BOLD),
            margin=15
        ),
        ft.Card(
            content=ft.Container(
                content=ft.Column([
                    ft.Text("Solar Flux (Солнечный поток)", weight=ft.FontWeight.W_500), flux_slider,
                    ft.Text("Magnit Index (Kp-индекс)", weight=ft.FontWeight.W_500), kp_slider,
                    ft.Text("Solar Wind Speed (Скорость ветра)", weight=ft.FontWeight.W_500), speed_slider,
                    ft.Text("Bz (Компонента ММП)", weight=ft.FontWeight.W_500), bz_slider,
                    ft.Text("Density (Плотность плазмы)", weight=ft.FontWeight.W_500), density_slider,
                ]),
                padding=15
            )
        ),
        ft.Row([analyze_btn], alignment="center"),
        status_card
    )


if __name__ == "__main__":
    ft.app(target=main)