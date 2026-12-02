"""Visual do app (tema escuro, barra lateral com logo/busca/filtro, grade de cards) e HTML dos cards."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from processing import human

CSS = """
<style>
/* ---- base ---- */
.stApp{background:#0b0d10;color:#e8eaed}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbarActions"],[data-testid="stMainMenu"],.stAppDeployButton,[data-testid="stDecoration"],footer{display:none!important}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:flex!important;visibility:visible!important;color:#e8eaed}
.block-container{padding-top:2rem;max-width:1400px}

/* ---- barra lateral ---- */
section[data-testid="stSidebar"]{background:#14171c;border-right:1px solid #1d2128}
section[data-testid="stSidebar"][aria-expanded="true"]{width:250px!important;min-width:250px!important;max-width:250px!important}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:1rem 1rem 1rem}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{height:2.2rem;padding:.4rem .6rem}

.logo{display:flex;align-items:center;justify-content:center;gap:10px;background:#f21c1c;color:#fff;
  padding:10px 12px;margin:0 0 18px;border-radius:14px;border:1px solid #1a0505}
.logo .play{display:inline-flex;align-items:center;justify-content:center;width:38px;height:27px;
  background:#fff;border:2px solid #1a1a1a;border-radius:8px}
.logo .play svg{display:block}
.logo b{font-size:17px;letter-spacing:.2px;font-weight:700}

.lbl{font-size:14px;color:#e8eaed;margin:0 0 6px 2px}

/* campo de busca em pílula, com a lupa (botão do form) dentro */
section[data-testid="stSidebar"] [data-testid="stForm"]{position:relative;border:0;padding:0}
section[data-testid="stSidebar"] .stTextInput input{border-radius:999px;background:#dcdcdc;color:#111;border:0;
  height:40px;padding-left:46px;font-size:14px}
section[data-testid="stSidebar"] .stTextInput [data-testid="stTextInputRootElement"],
section[data-testid="stSidebar"] .stTextInput [data-baseweb]{border-radius:999px!important;background:#dcdcdc!important;border:0!important}
section[data-testid="stSidebar"] [data-testid="stForm"] :is(.stElementContainer,.element-container,[data-testid="stElementContainer"]):has(button){
  position:absolute!important;left:8px;top:0;width:auto!important;z-index:2}
section[data-testid="stSidebar"] [data-testid="stForm"] button{width:34px!important;height:40px!important;min-height:40px!important;
  padding:0!important;border-radius:0!important;background:transparent!important;color:#111!important;border:0!important}
section[data-testid="stSidebar"] [data-testid="stForm"] button:hover{background:transparent!important;color:#0a8f80!important}
section[data-testid="stSidebar"] [data-testid="stForm"] button span{font-size:24px}

section[data-testid="stSidebar"] [data-testid="InputInstructions"]{display:none}

/* filtro (slider): tira o vermelho do tema e deixa tudo claro, como na referência */
section[data-testid="stSidebar"] [data-testid="stSlider"]{filter:grayscale(1) brightness(3)}
section[data-testid="stSidebar"] [data-testid="stSlider"] label p{font-size:14px}
section[data-testid="stSidebar"] [data-testid="stTickBar"] p{font-size:10px}

/* ---- botão principal (Gerar estatísticas / Voltar) ---- */
[data-testid="stMain"] .stButton button{background:#e0e0e0;color:#111;border:0;border-radius:2px;
  padding:4px 22px;min-height:0;height:auto;font-weight:500}
[data-testid="stMain"] .stButton button:hover{background:#19c5b0;color:#04110f}

/* ---- abas das estatísticas ---- */
div[data-testid="stTabs"] [role="tablist"]{gap:6px;border-bottom:0;flex-wrap:wrap}
div[data-testid="stTabs"] button[role="tab"]{background:#1b1f26;border-radius:999px;padding:4px 16px;height:auto;color:#aeb4bd}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{background:#19c5b0;color:#04110f;font-weight:600}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],div[data-testid="stTabs"] [data-baseweb="tab-border"]{display:none}

/* ---- grade de cards ---- */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px;margin-top:22px}
.vcard{display:block;background:#161a20;border-radius:6px;padding:4px 4px 8px;text-decoration:none!important;
  color:#e8eaed!important;border:1px solid transparent;transition:border-color .15s}
.vcard:hover{border-color:#19c5b0}
.vcard .th{position:relative;aspect-ratio:16/9;background:#232831;border-radius:4px;overflow:hidden}
.vcard .th img{width:100%;height:100%;object-fit:cover;display:block}
.vcard .bd{position:absolute;top:6px;right:6px;font-size:10px;font-weight:700;padding:0 6px;border-radius:3px;color:#04110f}
.bd.b{background:#9aa5b1}.bd.m{background:#4c9be8}.bd.a{background:#f4a261}.bd.v{background:#ff5d5d}
.vcard .ti{font-size:12px;margin:7px 3px 0;line-height:1.3;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;overflow:hidden}
.vcard .me{font-size:11px;color:#8b929c;margin:4px 3px 0;display:flex;gap:10px}
.hero{text-align:center;padding:90px 20px;color:#8b929c}.hero h2{color:#e8eaed;margin-bottom:6px}
</style>
"""

_PLAY = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M7 4.5v15l12.5-7.5z" fill="#e11"/></svg>'


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def logo() -> None:
    st.sidebar.markdown(f'<div class="logo"><span class="play">{_PLAY}</span><b>YouProcura</b></div>',
                        unsafe_allow_html=True)


_CLS = {"Baixo": "b", "Moderado": "m", "Alto": "a", "Muito alto": "v"}


def video_cards(df: pd.DataFrame, limit: int = 40) -> str:
    out = []
    e = html.escape
    for r in df.head(limit).itertuples():
        score = "" if pd.isna(r.viral_score) else f'<span class="bd {_CLS.get(r.viral_class, "b")}">{r.viral_score:.0f}</span>'
        views = getattr(r, "views", None)
        likes = getattr(r, "likes", None)
        stats = []
        if views is not None and not pd.isna(views):
            stats.append(f"<span>👁 {human(views)}</span>")
        if likes is not None and not pd.isna(likes):
            stats.append(f"<span>Curtidas {human(likes)}</span>")
        me = f'<div class="me">{"".join(stats)}</div>' if stats else ""
        out.append(
            f'<a class="vcard" href="{e(r.url)}" target="_blank" rel="noopener">'
            f'<div class="th"><img loading="lazy" alt="" src="https://i.ytimg.com/vi/{e(r.video_id)}/mqdefault.jpg">{score}</div>'
            f'<div class="ti">{e(r.title or "(sem título)")}</div>{me}</a>')
    return f'<div class="grid">{"".join(out)}</div>'