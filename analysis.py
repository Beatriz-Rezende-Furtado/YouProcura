from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from processing import add_derived, human

NUM_COLS = ["views", "age_days", "duration_s", "views_per_day", "likes", "comments", "engagement"]
NUM_LABELS = {"views": "Visualizações", "age_days": "Idade (dias, aprox.)", "duration_s": "Duração (s)",
              "views_per_day": "Views/dia", "likes": "Curtidas", "comments": "Comentários",
              "engagement": "Engajamento (%)"}

# ------------------------------------------------------------------ estatística descritiva
def descriptive(df: pd.DataFrame, col: str = "views") -> dict:
    s = df[col].dropna()
    if s.empty:
        return {}
    n = len(s)
    return {"n": n, "média": s.mean(), "mediana": s.median(),
            "desvio-padrão": s.std(ddof=1) if n > 1 else np.nan,
            "mínimo": s.min(), "Q1": s.quantile(.25), "Q3": s.quantile(.75), "máximo": s.max(),
            "assimetria": stats.skew(s) if n > 2 else np.nan,
            "curtose": stats.kurtosis(s) if n > 3 else np.nan,
            "coef. variação": s.std(ddof=1) / s.mean() if n > 1 and s.mean() else np.nan}


def descriptive_by_keyword(df: pd.DataFrame, col: str = "views") -> pd.DataFrame:
    rows = {k: descriptive(g, col) for k, g in df.groupby("keyword")}
    return pd.DataFrame(rows).T if rows else pd.DataFrame()


def flag_outliers(df: pd.DataFrame, col: str = "views", z_limit: float = 2.5) -> pd.DataFrame:
    """Valores atípicos por IQR (Tukey) e por z-score sobre log10 (adequado a dados muito assimétricos)."""
    out = df.copy()
    s = out[col]
    out["outlier_iqr"] = False
    out["z_log"] = np.nan
    out["outlier_z"] = False
    if s.notna().sum() >= 4:
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        out["outlier_iqr"] = ((s > q3 + 1.5 * iqr) | (s < q1 - 1.5 * iqr)).fillna(False)
        ls = np.log10(s.where(s > 0))
        if ls.notna().sum() >= 3 and ls.nunique() > 1:
            z = stats.zscore(ls.values, nan_policy="omit")
            out["z_log"] = z
            out["outlier_z"] = pd.Series(np.abs(z) > z_limit, index=out.index).fillna(False)
    return out


def correlation_matrices(df: pd.DataFrame, cols: list[str] | None = None, min_n: int = 5):
    """Correlação de Spearman (robusta a assimetria/outliers) + p-valores."""
    cols = [c for c in (cols or NUM_COLS) if c in df and df[c].notna().sum() >= min_n and df[c].nunique() > 1]
    r = pd.DataFrame(np.nan, index=cols, columns=cols)
    p = r.copy()
    for i, a in enumerate(cols):
        for b in cols[i:]:
            sub = df[[a, b]].dropna()
            if a == b:
                r.loc[a, b], p.loc[a, b] = 1.0, 0.0
            elif len(sub) >= min_n and sub[a].nunique() > 1 and sub[b].nunique() > 1:
                rho, pv = stats.spearmanr(sub[a], sub[b])
                r.loc[a, b] = r.loc[b, a] = rho
                p.loc[a, b] = p.loc[b, a] = pv
    return r, p


def distribution_test(df: pd.DataFrame, col: str = "views") -> dict:
    """Testa normalidade na escala original e em log10 (D'Agostino-K² ou Shapiro-Wilk)."""
    s = df[col].dropna()
    s = s[s > 0]
    res = {"n": len(s)}
    if len(s) < 3:
        return res

    def test(x):
        if len(x) >= 20:
            st, p = stats.normaltest(x); return "D'Agostino-Pearson", st, p
        st, p = stats.shapiro(x); return "Shapiro-Wilk", st, p

    for label, x in [("original", s.values), ("log10", np.log10(s.values))]:
        if np.ptp(x) > 0:
            name, st, p = test(x)
            res[label] = {"teste": name, "estatística": st, "p": p, "normal (α=0,05)": bool(p > 0.05)}
    return res


def group_comparison(df: pd.DataFrame, value: str, group: str, min_group: int = 2):
    """Compara um indicador entre grupos: Mann-Whitney (2 grupos) ou Kruskal-Wallis (3+)."""
    d = df[[value, group]].dropna()
    groups = {g: x[value].values for g, x in d.groupby(group) if len(x) >= min_group}
    summary = d.groupby(group)[value].agg(n="count", mediana="median", média="mean").sort_values("mediana", ascending=False)
    res = {"summary": summary, "test": None, "p": np.nan, "stat": np.nan}
    if len(groups) == 2:
        a, b = list(groups.values())
        res["stat"], res["p"] = stats.mannwhitneyu(a, b, alternative="two-sided"); res["test"] = "Mann-Whitney U"
    elif len(groups) >= 3:
        res["stat"], res["p"] = stats.kruskal(*groups.values()); res["test"] = "Kruskal-Wallis"
    return res


def completeness(df: pd.DataFrame) -> pd.DataFrame:
    """Quanto de cada campo foi realmente coletado (o resto é AUSENTE)."""
    cols = ["views", "likes", "comments", "published_text", "publish_datetime", "duration_s", "channel", "category"]
    rows = [{"campo": c, "coletado": int(df[c].notna().sum()), "ausente": int(df[c].isna().sum()),
             "% coletado": 100 * df[c].notna().mean()} for c in cols if c in df]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ índice de potencial viral
WEIGHTS = {"views": 0.25, "velocity": 0.25, "engagement": 0.20, "recency": 0.10, "relative": 0.20}
CLASS_LABELS = ["Baixo", "Moderado", "Alto", "Muito alto"]


def _pct_rank(s: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=s.index)
    v = s.dropna()
    if len(v) >= 2:
        out.loc[v.index] = (stats.rankdata(v, method="average") - 1) / (len(v) - 1) * 100
    elif len(v) == 1:
        out.loc[v.index] = 50.0
    return out


def compute_viral_score(df: pd.DataFrame) -> pd.DataFrame:
    """Índice comparativo 0–100 (relativo ao conjunto pesquisado, NÃO uma probabilidade de viralizar).

    Componentes (0–100):  visualizações (percentil do log10)  | velocidade (views/dia, percentil)
    | engajamento (percentil, se houver) | recência (exp(-idade/180d)) | desempenho relativo ao tema
    (views / mediana do tema, r/(r+1)).  Pesos em WEIGHTS; se um componente é ausente, os pesos dos
    demais são renormalizados — o índice nunca "inventa" um valor ausente.
    """
    df = add_derived(df)
    if df.empty:
        return df
    comp = pd.DataFrame(index=df.index)
    comp["views"] = _pct_rank(np.log10(df["views"].where(df["views"] > 0)))
    comp["velocity"] = _pct_rank(df["views_per_day"])
    comp["engagement"] = _pct_rank(df["engagement"])
    comp["recency"] = 100 * np.exp(-df["age_days"] / 180)
    med = df.groupby("keyword")["views"].transform("median")
    ratio = df["views"] / med.replace(0, np.nan)
    comp["relative"] = 100 * ratio / (ratio + 1)
    w = pd.Series(WEIGHTS)
    avail = comp.notna()
    num = (comp.fillna(0) * w).sum(axis=1)
    den = (avail * w).sum(axis=1).replace(0, np.nan)
    df["viral_score"] = (num / den).round(1)
    df["viral_class"] = pd.cut(df["viral_score"], bins=[-0.1, 25, 50, 75, 100.1], labels=CLASS_LABELS,
                               right=False).astype(object)
    df["score_components"] = avail.sum(axis=1)
    for c in comp:
        df[f"c_{c}"] = comp[c].round(1)
    return df


# ------------------------------------------------------------------ oportunidades de replicação
_STOP = set("""de da do das dos para por com sem uma um uns umas que como mais menos sobre entre ate até
the and for with you your how what why this that from are was not but all can will tem ser foi nos nas
em no na os as ao aos seu sua seus suas isso isto esse essa este esta vs não nao 2023 2024 2025 2026 2027 mil""".split())


def tokens(title) -> list[str]:
    if not isinstance(title, str):
        return []
    return [t for t in re.findall(r"[a-zà-ú0-9]+", title.lower()) if len(t) > 2 and t not in _STOP and not t.isdigit()]


def title_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["title"].fillna("")
    out = pd.DataFrame(index=df.index)
    out["title_len"] = t.str.len()
    out["has_number"] = t.str.contains(r"\d")
    out["has_question"] = t.str.contains(r"\?")
    out["has_exclamation"] = t.str.contains("!")
    out["has_caps_word"] = t.str.contains(r"\b[A-ZÀ-Ú]{4,}\b")
    return out


def opportunities(scored: pd.DataFrame, top_q: float = 0.75) -> dict:
    """Compara o quartil superior do índice com o restante. Resultados são ASSOCIAÇÕES, não causas."""
    d = scored.dropna(subset=["viral_score"])
    if len(d) < 8:
        return {"ok": False, "msg": "Poucos vídeos (<8) para comparar grupos. Colete mais resultados."}
    thr = d["viral_score"].quantile(top_q)
    top, rest = d[d["viral_score"] >= thr], d[d["viral_score"] < thr]
    feats = title_features(d)
    f_top, f_rest = feats.loc[top.index], feats.loc[rest.index]
    comp = pd.DataFrame({
        "Top (quartil superior)": [f_top["title_len"].mean(), f_top["has_number"].mean() * 100,
                                   f_top["has_question"].mean() * 100, f_top["has_caps_word"].mean() * 100,
                                   top["duration_s"].median() / 60, top["age_days"].median()],
        "Demais": [f_rest["title_len"].mean(), f_rest["has_number"].mean() * 100,
                   f_rest["has_question"].mean() * 100, f_rest["has_caps_word"].mean() * 100,
                   rest["duration_s"].median() / 60, rest["age_days"].median()],
    }, index=["Tamanho médio do título (caracteres)", "% títulos com número", "% títulos com pergunta",
              "% títulos com palavra em CAIXA ALTA", "Duração mediana (min)", "Idade mediana (dias)"])
    c_top = Counter(w for t in top["title"] for w in set(tokens(t)))
    c_all = Counter(w for t in d["title"] for w in set(tokens(t)))
    terms = pd.DataFrame([{"termo": w, "vídeos (top)": n, "vídeos (total)": c_all[w],
                           "% no top": 100 * n / len(top)} for w, n in c_top.most_common(15) if n >= 2])
    bigr = Counter()
    for t in top["title"]:
        tk = tokens(t)
        bigr.update(set(zip(tk, tk[1:])))
    bigrams = [(" ".join(b), n) for b, n in bigr.most_common(10) if n >= 2]
    fmt = (d.groupby("title_format")["viral_score"].agg(n="count", score_mediano="median", views_mediana=lambda s: d.loc[s.index, "views"].median())
           .sort_values("score_mediano", ascending=False))
    chan = (d.groupby("channel").agg(videos=("video_id", "count"), views_total=("views", "sum"),
                                     score_medio=("viral_score", "mean")).sort_values(["videos", "views_total"], ascending=False).head(10))
    return {"ok": True, "threshold": thr, "n_top": len(top), "comparison": comp, "terms": terms,
            "bigrams": bigrams, "formats": fmt, "channels": chan, "top": top}


def content_ideas(scored: pd.DataFrame, keyword: str, opp: dict) -> list[str]:
    """Hipóteses de conteúdo ORIGINAL a partir dos padrões — não são cópias nem garantias de resultado."""
    if not opp.get("ok"):
        return []
    sub = scored[scored["keyword"] == keyword]
    top_terms = [t for t in opp["terms"]["termo"].tolist() if t != keyword.lower()][:4] if len(opp["terms"]) else []
    fmts = opp["formats"]
    fmt = fmts.index[0] if len(fmts) else "Tutorial / Aula"
    dur = opp["comparison"].loc["Duração mediana (min)", "Top (quartil superior)"]
    dur_txt = f"~{dur:.0f} min" if pd.notna(dur) else "duração a definir"
    ideas = [
        f"**{fmt} sobre “{keyword}”** ({dur_txt}), combinando os termos recorrentes **{', '.join(top_terms[:3]) or '—'}** "
        "com um ângulo próprio (ex.: um caso real do seu grupo, dados autorais ou uma demonstração prática).",
        f"**Lacuna de formato:** formatos pouco frequentes entre os resultados de “{keyword}” "
        f"({', '.join(fmts.sort_values('n').index[:2]) if len(fmts) else '—'}) podem ser uma oportunidade de diferenciação — teste com um piloto.",
        "**Título original** seguindo os traços associados ao topo (ex.: número/pergunta, se a tabela de características indicar), "
        "sem copiar títulos existentes.",
        "**Série curta + versão longa:** valide o tema com um vídeo curto e aprofunde em um vídeo longo, comparando o desempenho real depois.",
    ]
    return ideas


# ------------------------------------------------------------------ respostas do desafio
def interpretation(scored: pd.DataFrame) -> list[tuple[str, str]]:
    """Rascunho automático das 6 perguntas — o grupo deve revisar, validar e aprofundar no relatório."""
    out: list[tuple[str, str]] = []
    d = scored.dropna(subset=["views"])
    n_kw = d["keyword"].nunique()
    if d.empty:
        return [("Sem dados", "Colete dados antes.")]
    if n_kw < 3:
        out.append(("⚠️ Requisito", f"Há apenas {n_kw} assunto(s) coletado(s); a atividade pede pelo menos 3."))
    g = d.groupby("keyword")["views"].agg(mediana="median", maximo="max", total="sum", n="count").sort_values("mediana", ascending=False)
    top_kw = g.index[0]
    out.append(("1. Qual assunto apresentou os vídeos com maior número de visualizações?",
                f"Pela **mediana**, “{top_kw}” ({human(g.loc[top_kw, 'mediana'])}); pelo **maior vídeo isolado**, “{g['maximo'].idxmax()}” "
                f"({human(g['maximo'].max())}). A mediana é preferível porque as visualizações são muito assimétricas.\n\n"
                + _md_table(g.assign(mediana=g["mediana"].map(human), maximo=g["maximo"].map(human), total=g["total"].map(human)))))
    opp = opportunities(scored)
    if opp["ok"]:
        c = opp["comparison"]
        lines = [f"- {i}: top = {r.iloc[0]:.1f} × demais = {r.iloc[1]:.1f}" for i, r in c.iterrows()]
        terms = ", ".join(opp["terms"]["termo"].head(6)) if len(opp["terms"]) else "—"
        out.append(("2. Quais características aparecem nos conteúdos de melhor desempenho?",
                    "Comparando o quartil superior do índice viral com os demais (associação, não causa):\n" + "\n".join(lines)
                    + f"\n\nTermos recorrentes nos títulos do topo: **{terms}**."))
    else:
        out.append(("2. Características dos melhores", opp["msg"]))
    cmp_ = group_comparison(d.assign(vpd=d["views_per_day"] if "views_per_day" in d else np.nan), "vpd", "duration_bucket")
    if len(cmp_["summary"]):
        s = cmp_["summary"].copy(); s["mediana"] = s["mediana"].map(human); s["média"] = s["média"].map(human)
        t = (f"{cmp_['test']}: estatística={cmp_['stat']:.2f}, p={cmp_['p']:.4f} → "
             + ("diferença estatisticamente significativa (α=0,05)." if cmp_["p"] < .05 else "sem evidência de diferença significativa (α=0,05).")
             ) if cmp_["test"] else "Grupos insuficientes para teste."
        out.append(("3. Existem diferenças entre vídeos curtos e longos? (views/dia)", _md_table(s) + "\n\n" + t))
    gt = d.groupby("keyword").agg(total=("views", "sum"), vpd=("views_per_day", "median")).sort_values("vpd", ascending=False)
    out.append(("4. Quais temas parecem apresentar maior interesse?",
                f"Maior velocidade mediana (views/dia): **{gt.index[0]}** ({human(gt['vpd'].iloc[0])}/dia); "
                f"maior volume total de visualizações: **{gt['total'].idxmax()}** ({human(gt['total'].max())}). "
                "‘Interesse’ aqui é aproximado por visualizações; não mede intenção de busca nem qualidade."))
    if opp["ok"]:
        out.append(("5. Quais oportunidades de criação de conteúdo foram identificadas?",
                    "Formatos por score mediano:\n\n" + _md_table(opp["formats"].round(1)) +
                    "\n\nOs formatos/termos acima do esperado e pouco saturados (n baixo, score alto) são candidatos a teste."))
        ideas = content_ideas(scored, top_kw, opp)
        out.append(("6. Como desenvolver um conteúdo original inspirado nos padrões?", "\n".join(f"- {i}" for i in ideas)))
    return out


def _md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = "\n".join("| " + " | ".join("—" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r) + " |"
                     for r in df.itertuples(index=False))
    return head + rows
