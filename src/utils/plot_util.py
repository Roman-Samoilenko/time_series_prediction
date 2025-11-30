import plotly.graph_objects as go
import plotly.io as pio


def make_plot(
    historical_dates: list[str],
    historical_values: list[float],
    forecast_dates: list[str],
    forecast_values: list[float],
) -> str:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=historical_dates,
            y=historical_values,
            mode="lines",
            name="Исторические данные",
            line={"color": "#10b981", "width": 2},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_values,
            mode="lines",
            name="Прогноз",
            line={"width": 2, "dash": "dash"},
        )
    )

    fig.update_layout(
        title="Прогноз продаж",
        template="plotly_dark",
        xaxis_title="Дата",
        yaxis_title="Объём продаж",
        showlegend=True,
        legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(0,0,0,0)"},
        height=700,
        margin={"l": 50, "r": 50, "t": 80, "b": 50},
        plot_bgcolor="#1e1e1e",
        paper_bgcolor="#1e1e1e",
    )

    fig.update_xaxes(showgrid=True, gridcolor="#333333")
    fig.update_yaxes(showgrid=True, gridcolor="#333333")

    return pio.to_html(fig, include_plotlyjs=False, full_html=False)