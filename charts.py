from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analysis import NUM_LABELS
from processing import DURATION_LABELS, human

_WEEK = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
import plotly.io as pio
pio.templates["yv"] = pio.templates["plotly_dark"]
pio.templates["yv"].layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
_TPL = "yv"


def top_videos_bar(df: pd.DataFrame, col: str = "views", n: int = 10):
    d = df.dropna(subset=[col]).nlargest(n, col).iloc[::-1]
    d = d.assign(label=d["title"].fillna("(sem título)").str.slice(0, 55))
    fig = px.bar(d, x=col, y="label", color="keyword", orientation="h", hover_data=["channel"], template=_TPL,
                 labels={col: NUM_LABELS.get(col, col), "label": "", "keyword": "Tema"}, title=f"Top {n} vídeos — {NUM_LABELS.get(col, col)}")
    fig.update_layout(height=450, legend_title_text="Tema")
    return fig


def views_distribution(df: pd.DataFrame):
    d = df[df["views"] > 0]
    fig = px.histogram(d, x=np.log10(d["views"]), color="keyword", nbins=25, barmode="overlay", opacity=.65,
                       template=_TPL, labels={"x": "log10(visualizações)", "color": "Tema"},
                       title="Distribuição de visualizações (escala log10)")
    fig.update_layout(xaxis_title="log10(visualizações)  —  5 = 100 mil, 6 = 1 mi", yaxis_title="Vídeos")
    return fig


def views_boxplot(df: pd.DataFrame):
    d = df[df["views"] > 0]
    fig = px.box(d, x="keyword", y="views", points="all", log_y=True, hover_data=["title", "channel"],
                 template=_TPL, labels={"keyword": "Tema", "views": "Visualizações (log)"},
                 title="Visualizações por tema (caixas = IQR; pontos fora = atípicos)")
    return fig


def age_vs_views(df: pd.DataFrame):
    d = df.dropna(subset=["views", "age_days"])
    d = d[d["views"] > 0]
    fig = px.scatter(d, x="age_days", y="views", color="keyword", size=d["viral_score"].fillna(10).clip(lower=5)
                     if "viral_score" in d else None, log_x=True, log_y=True, hover_data=["title", "channel"],
                     template=_TPL, labels={"age_days": "Idade (dias, aprox.)", "views": "Visualizações", "keyword": "Tema"},
                     title="Idade × visualizações (tamanho = índice viral)")
    return fig


def duration_vs_velocity(df: pd.DataFrame):
    d = df.dropna(subset=["duration_s", "views_per_day"])
    d = d.assign(duration_min=d["duration_s"] / 60)
    fig = px.scatter(d, x="duration_min", y="views_per_day", color="keyword", log_x=True, log_y=True,
                     hover_data=["title"], template=_TPL, trendline=None,
                     labels={"duration_min": "Duração (min)", "views_per_day": "Views/dia", "keyword": "Tema"},
                     title="Duração × velocidade de visualizações")
    return fig


def class_distribution(df: pd.DataFrame):
    d = df.dropna(subset=["viral_class"]).groupby(["keyword", "viral_class"]).size().reset_index(name="vídeos")
    fig = px.bar(d, x="keyword", y="vídeos", color="viral_class", template=_TPL,
                 category_orders={"viral_class": ["Baixo", "Moderado", "Alto", "Muito alto"]},
                 color_discrete_map={"Baixo": "#9aa5b1", "Moderado": "#4c9be8", "Alto": "#f4a261", "Muito alto": "#e63946"},
                 labels={"keyword": "Tema", "viral_class": "Potencial"}, title="Classificação de potencial viral por tema")
    return fig


def channel_bar(df: pd.DataFrame, n: int = 10):
    d = df.groupby("channel").agg(vídeos=("video_id", "count"), views=("views", "sum")).nlargest(n, "views").iloc[::-1].reset_index()
    return px.bar(d, x="views", y="channel", orientation="h", hover_data=["vídeos"], template=_TPL,
                  labels={"views": "Visualizações somadas", "channel": ""}, title=f"Canais com mais visualizações (top {n})")


def correlation_heatmap(r: pd.DataFrame, p: pd.DataFrame):
    if r.empty:
        return None
    lab = [NUM_LABELS.get(c, c) for c in r.columns]
    text = r.round(2).astype(str).where(r.notna(), "")
    star = p.map(lambda v: "*" if pd.notna(v) and v < .05 and v > 0 else "")
    text = text + star
    fig = go.Figure(go.Heatmap(z=r.values, x=lab, y=lab, zmin=-1, zmax=1, colorscale="RdBu_r", text=text.values,
                               texttemplate="%{text}", hovertemplate="%{y} × %{x}<br>ρ=%{z:.2f}<extra></extra>"))
    fig.update_layout(title="Correlação de Spearman (* = p < 0,05) — associação não implica causa",
                      template=_TPL, height=480)
    return fig


def heatmap_pivot(df: pd.DataFrame, row: str, col: str, value: str = "views", agg: str = "median",
                  title: str = "", col_order: list[str] | None = None, log_color: bool = True):
    """Mapa de calor tema × dimensão. Texto da célula = valor (n=amostra). Células com n<3 ficam em itálico/aviso."""
    d = df.dropna(subset=[row, col])
    if agg == "count":
        piv = d.pivot_table(index=row, columns=col, values="video_id", aggfunc="count", observed=True)
        cnt = piv
    else:
        d = d.dropna(subset=[value])
        if d.empty:
            return None
        piv = d.pivot_table(index=row, columns=col, values=value, aggfunc=agg, observed=True)
        cnt = d.pivot_table(index=row, columns=col, values=value, aggfunc="count", observed=True)
    if piv.empty:
        return None
    if col_order:
        order = [c for c in col_order if c in piv.columns]
        piv, cnt = piv[order], cnt[order]
    z = np.log10(piv.where(piv > 0)) if (log_color and agg != "count") else piv
    fmt = (lambda v: f"{int(v)}") if agg == "count" else human
    text = np.array([[("" if pd.isna(v) else f"{fmt(v)}<br>n={int(cnt.loc[r, c])}" + ("⚠" if cnt.loc[r, c] < 3 else ""))
                      for c, v in row_.items()] for r, row_ in piv.iterrows()])
    fig = go.Figure(go.Heatmap(z=z.values, x=[str(c) for c in piv.columns], y=[str(i) for i in piv.index],
                               text=text, texttemplate="%{text}", colorscale="YlOrRd", colorbar_title="intensidade",
                               hovertemplate="%{y} × %{x}<br>%{text}<extra></extra>", xgap=2, ygap=2))
    fig.update_layout(title=title + "  (⚠ = n<3, interpretar com cautela)", template=_TPL, height=max(380, 90 * len(piv) + 160))
    return fig


def weekday_hour_heatmap(df: pd.DataFrame, value: str = "views", agg: str = "median"):
    d = df.dropna(subset=["pub_weekday", "pub_hour"]).copy()
    if d.empty:
        return None
    d["pub_hour"] = d["pub_hour"].astype(int).map(lambda h: f"{h:02d}h")
    fig = heatmap_pivot(d, "pub_weekday", "pub_hour", value=value, agg=agg,
                        title=f"Dia da semana × hora de publicação ({agg} de {NUM_LABELS.get(value, value)}; fuso America/São_Paulo)",
                        col_order=[f"{h:02d}h" for h in range(24)])
    if fig is not None:
        fig.update_yaxes(categoryorder="array", categoryarray=_WEEK, autorange="reversed")
    return fig
