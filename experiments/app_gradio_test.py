import gradio as gr


def estimate_fuel_saved(outage_hours: float, solar_kw: float) -> float:
    return round(outage_hours * solar_kw * 0.18, 2)


demo = gr.Interface(
    fn=estimate_fuel_saved,
    inputs=[
        gr.Slider(minimum=0, maximum=24, value=6, step=1, label="Daily Grid Outage Hours"),
        gr.Slider(minimum=0, maximum=15, value=3, step=0.5, label="Added Solar Capacity (kW)"),
    ],
    outputs=gr.Number(label="Estimated Daily Diesel Saved (L)"),
    title="Telecom Tower Diesel Saver — Gradio Test",
)

if __name__ == "__main__":
    demo.launch()