"""YouProcura — YouTube Viral Intelligence (dashboard Streamlit).  Execute:  streamlit run app.py"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

import analysis as an
import charts as ch
import database as db
import style
from processing import DURATION_LABELS, build_dataframe, fmt_duration, human
from report import build_report

st.set_page_config(page_title="YouProcura", page_icon="▶", layout="wide")
style.inject()
st.session_state.setdefault("view", "videos")


def _show_stats():
    st.session_state.view = "stats"


def _show_videos():
    st.session_state.view = "videos"


# ----------------------------------------------------------------------------- sidebar
# Configurações fixas (antes ficavam em campos na barra lateral).
db_path = db.DB_DEFAULT
api_key = os.environ.get("YOUTUBE_API_KEY", "")          # opcional: se definida, usa a API oficial
source = "API oficial (opcional)" if api_key else "Navegação pública (Playwright)"
enrich = 0
headless = True

style.logo()
st.sidebar.markdown('<div class="lbl">Encontre mais vistos</div>', unsafe_allow_html=True)
with st.sidebar.form("search", border=False):
    kw_text = st.text_input("Pesquisar", "", label_visibility="collapsed")
    go_btn = st.form_submit_button(":material/search:", help="Pesquisar")
max_results = st.sidebar.slider("Filtro", 10, 30, 20, step=5)

# pesquisar sempre volta para a grade de vídeos (antes de desenhar o botão do topo)
if go_btn and kw_text.strip():
    st.session_state.view = "videos"

# botão do topo: alterna entre a grade de vídeos e as estatísticas
if st.session_state.view == "videos":
    st.button("Gerar estatísticas", on_click=_show_stats)
else:
    st.button("← Voltar aos vídeos", on_click=_show_videos)

# ----------------------------------------------------------------------------- coleta (um assunto por vez)
if go_btn:
    kw = kw_text.strip()
    if not kw:
        st.sidebar.error("Digite um assunto para pesquisar.")
    else:
        st.session_state.view = "videos"
        with st.status("Pesquisando no YouTube…", expanded=True) as status:
            try:
                if source.startswith("Nav"):
                    import scraper
                    raw = scraper.collect(kw, max_results, headless=headless, enrich_top=enrich, log=st.write)
                    src = "playwright"
                else:
                    import api_collector
                    if not api_key:
                        raise ValueError("Informe a chave da API.")
                    raw, src = api_collector.collect(kw, api_key, max_results), "api"
                df_new = build_dataframe(raw, kw, src)
                st.write(f"→ {len(df_new)} vídeos únicos tratados e salvos.")
                db.save_videos(df_new, db_path)
                st.session_state.current_kw = kw
                status.update(label="Pesquisa concluída", state="complete")
            except Exception as exc:                         # BlockedError, timeout, rede…
                import traceback
                name = exc.__class__.__name__
                status.update(label=f"Pesquisa interrompida: {name}", state="error")
                st.error(f"{name}: {exc}")
                if name == "BlockedError":
                    st.warning("A plataforma pediu verificação. Não tentamos contornar. Espere um pouco, reduza o volume ou use a API oficial.")
                else:
                    st.caption("Se for erro de seletor/estrutura, ajuste `scraper.py`. Detalhe técnico:")
                    st.code(traceback.format_exc())

# ----------------------------------------------------------------------------- dados
raw_df = db.load_videos(db_path)
if raw_df.empty:
    st.markdown('<div class="hero"><h2>Pesquise um assunto para começar</h2>'
                '<p>Digite um assunto na barra lateral e clique na lupa.</p></div>', unsafe_allow_html=True)
    st.stop()

scored = an.compute_viral_score(raw_df)          # índice relativo a tudo que já foi pesquisado
flagged = an.flag_outliers(scored, "views")
scored["outlier"] = flagged["outlier_iqr"] | flagged["outlier_z"]
scored["z_log"] = flagged["z_log"]
all_kw = sorted(scored["keyword"].unique())
latest_kw = raw_df.sort_values("collected_at")["keyword"].iloc[-1]
current_kw = st.session_state.get("current_kw")
if current_kw not in all_kw:
    current_kw = latest_kw

# ----------------------------------------------------------------------------- vídeos (grade de cards)
if st.session_state.view == "videos":
    grid = scored[scored["keyword"] == current_kw].sort_values("viral_score", ascending=False)
    st.markdown(style.video_cards(grid), unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------------- estatísticas (todas as pesquisas salvas)
st.subheader("Estatísticas")

tabs = st.tabs(["Visão geral", "Ranking", "Análise estatística", "Mapa de calor", "Oportunidades", "Interpretação", "Dados & relatório"])

# ----------------------------------------------------------------------------- visão geral
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Vídeos encontrados", len(scored))
    c[1].metric("Total de visualizações", human(scored["views"].sum()))
    c[2].metric("Média de visualizações", human(scored["views"].mean()))
    c[3].metric("Mediana", human(scored["views"].median()))
    eng = scored["engagement"].dropna()
    c[4].metric("Engajamento médio", f"{eng.mean():.2f}%" if len(eng) else "n/d",
                help="(curtidas + comentários) / views × 100, só onde ambos foram coletados." if len(eng) else
                "Sem curtidas/comentários coletados. Use 'Ler página do vídeo' ou a API oficial.")
    if len(eng):
        st.caption(f"Engajamento calculável em {len(eng)} de {len(scored)} vídeos.")
    a, b = st.columns(2)
    a.plotly_chart(ch.views_distribution(scored), width="stretch")
    b.plotly_chart(ch.class_distribution(scored), width="stretch")
    st.plotly_chart(ch.age_vs_views(scored), width="stretch")

# ----------------------------------------------------------------------------- ranking
with tabs[1]:
    metric = st.selectbox("Ordenar por", ["viral_score", "views", "views_per_day", "engagement"],
                          format_func=lambda c: {"viral_score": "Índice viral", **an.NUM_LABELS}[c])
    st.plotly_chart(ch.top_videos_bar(scored, metric if metric != "viral_score" else "viral_score"), width="stretch")
    rank = scored.sort_values(metric, ascending=False).head(30)[
        ["title", "channel", "keyword", "views", "views_per_day", "duration_s", "age_days", "engagement", "viral_score", "viral_class", "url"]]
    st.dataframe(rank, width="stretch", hide_index=True, column_config={
        "title": "Título", "channel": "Canal", "keyword": "Tema", "views": st.column_config.NumberColumn("Views", format="%d"),
        "views_per_day": st.column_config.NumberColumn("Views/dia (calc.)", format="%.0f"),
        "duration_s": st.column_config.NumberColumn("Duração (s)", format="%d"),
        "age_days": st.column_config.NumberColumn("Idade (dias, aprox.)", format="%.0f"),
        "engagement": st.column_config.NumberColumn("Engaj. % (calc.)", format="%.2f"),
        "viral_score": st.column_config.ProgressColumn("Índice viral", min_value=0, max_value=100, format="%.0f"),
        "viral_class": "Potencial", "url": st.column_config.LinkColumn("Link", display_text="abrir")})
    a, b = st.columns(2)
    a.plotly_chart(ch.channel_bar(scored), width="stretch")
    comp = scored.groupby("keyword").agg(vídeos=("video_id", "count"), mediana_views=("views", "median"),
                                          média_views=("views", "mean"), mediana_views_dia=("views_per_day", "median"),
                                          score_médio=("viral_score", "mean")).round(1)
    b.subheader("Comparação entre temas")
    b.dataframe(comp, width="stretch")

# ----------------------------------------------------------------------------- estatística
with tabs[2]:
    st.subheader("Medidas descritivas (SciPy/NumPy)")
    col = st.selectbox("Variável", [c for c in an.NUM_COLS if scored[c].notna().any()], format_func=lambda c: an.NUM_LABELS[c])
    left, right = st.columns([1, 2])
    d = an.descriptive(scored, col)
    left.dataframe(pd.DataFrame({"valor": d}).map(lambda v: round(float(v), 3) if pd.notna(v) else v), width="stretch")
    right.dataframe(an.descriptive_by_keyword(scored, col).round(2), width="stretch")
    st.subheader("Distribuição")
    dist = an.distribution_test(scored, "views")
    for k in ("original", "log10"):
        if k in dist:
            t = dist[k]
            st.write(f"Escala **{k}** — {t['teste']}: estatística = {t['estatística']:.3f}, p = {t['p']:.4g} → "
                     + ("compatível com normal." if t["normal (α=0,05)"] else "**rejeita** normalidade (esperado: views são muito assimétricas)."))
    st.plotly_chart(ch.views_boxplot(scored), width="stretch")
    st.subheader("Correlações")
    r, p = an.correlation_matrices(scored)
    fig = ch.correlation_heatmap(r, p)
    if fig:
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Poucas variáveis com dados suficientes (mín. 5 observações) para correlação.")
    st.subheader("Valores atípicos")
    out = scored[scored["outlier"]].sort_values("views", ascending=False)
    st.write(f"**{len(out)}** atípico(s) por IQR de Tukey ou |z| > 2,5 sobre log10(views).")
    if len(out):
        st.dataframe(out[["title", "channel", "keyword", "views", "z_log"]], width="stretch", hide_index=True)
    st.subheader("Curto × longo")
    cmp_ = an.group_comparison(scored, "views_per_day", "duration_bucket")
    st.dataframe(cmp_["summary"].round(1), width="stretch")
    if cmp_["test"]:
        st.write(f"{cmp_['test']}: estatística = {cmp_['stat']:.2f}, p = {cmp_['p']:.4f}")
    st.plotly_chart(ch.duration_vs_velocity(scored), width="stretch")

# ----------------------------------------------------------------------------- mapa de calor
with tabs[3]:
    st.caption("⚠️ Os mapas mostram **associações** na amostra, não causas. Cada célula traz o tamanho da amostra (n).")
    metric_map = {"Mediana de visualizações": ("views", "median"), "Mediana de views/dia": ("views_per_day", "median"),
                  "Índice viral mediano": ("viral_score", "median"), "Quantidade de vídeos": ("views", "count")}
    dims = {"Tema × Faixa de duração": ("keyword", "duration_bucket", DURATION_LABELS),
            "Tema × Formato do título": ("keyword", "title_format", None),
            "Tema × Categoria do YouTube": ("keyword", "category", None),
            "Tema × Classe de potencial": ("keyword", "viral_class", ["Baixo", "Moderado", "Alto", "Muito alto"]),
            "Dia × Hora de publicação": None}
    a, b = st.columns(2)
    dim = a.selectbox("Comparar", list(dims))
    mname = b.selectbox("Métrica", list(metric_map))
    value, agg = metric_map[mname]
    if dims[dim] is None:
        fig = ch.weekday_hour_heatmap(scored, value, agg)
        if fig is None:
            st.info("Dia/hora exigem a data de publicação exata: use **Ler página do vídeo** (Playwright) ou a **API oficial**.")
    else:
        row, colx, order = dims[dim]
        fig = ch.heatmap_pivot(scored, row, colx, value, agg, f"{dim} — {mname}", col_order=order)
        if fig is None:
            st.info("Sem dados suficientes para esta combinação (ex.: categoria exige leitura da página do vídeo).")
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- oportunidades
with tabs[4]:
    opp = an.opportunities(scored)
    if not opp["ok"]:
        st.info(opp["msg"])
    else:
        st.write(f"Quartil superior do índice viral: **{opp['n_top']}** vídeos (índice ≥ {opp['threshold']:.0f}).")
        a, b = st.columns(2)
        a.subheader("Características: topo × demais")
        a.dataframe(opp["comparison"].round(1), width="stretch")
        b.subheader("Termos recorrentes no topo")
        b.dataframe(opp["terms"].round(1), width="stretch", hide_index=True)
        if opp["bigrams"]:
            st.write("**Expressões recorrentes:** " + " · ".join(f"{t} ({n})" for t, n in opp["bigrams"]))
        a, b = st.columns(2)
        a.subheader("Formatos de conteúdo")
        a.dataframe(opp["formats"].round(1), width="stretch")
        b.subheader("Canais recorrentes")
        b.dataframe(opp["channels"].round(1), width="stretch")
        st.subheader("💡 Propostas de conteúdo original (hipóteses a testar)")
        for kw in sorted(scored["keyword"].unique()):
            with st.expander(kw):
                for idea in an.content_ideas(scored, kw, opp):
                    st.markdown(f"- {idea}")
        st.caption("As propostas são hipóteses derivadas de padrões; criem conteúdo **original** — não copiem títulos, roteiros ou imagens.")

# ----------------------------------------------------------------------------- interpretação
with tabs[5]:
    for q, a in an.interpretation(scored):
        st.markdown(f"#### {q}")
        st.markdown(a)

# ----------------------------------------------------------------------------- dados
with tabs[6]:
    st.subheader("Completude (coletado × ausente)")
    st.dataframe(an.completeness(scored).round(1), width="stretch", hide_index=True)
    st.subheader("Tabela completa")
    show = scored.copy()
    show["duration"] = show["duration_s"].map(fmt_duration)
    st.dataframe(show.drop(columns=["is_live"], errors="ignore"), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ CSV dos dados", scored.to_csv(index=False).encode("utf-8-sig"), "youtube_viral_dados.csv", "text/csv")
    c2.download_button("⬇️ Relatório estatístico (.md)", build_report(scored).encode("utf-8"), "relatorio_estatistico.md", "text/markdown")