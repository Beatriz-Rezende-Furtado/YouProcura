from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

import analysis as an
from analysis import _md_table
from processing import human


def _fmt_stats(d: dict) -> pd.DataFrame:
    return pd.DataFrame({"valor": {k: (human(v) if k not in ("assimetria", "curtose", "coef. variação", "n") else round(float(v), 3))
                                    for k, v in d.items()}})


def build_report(scored: pd.DataFrame) -> str:
    L = [f"# Relatório de Análise Estatística — YouTube Viral Intelligence",
         f"_Gerado em {datetime.now():%d/%m/%Y %H:%M}_\n"]
    L += ["## 1. Escopo e método",
          f"- Vídeos analisados: **{len(scored)}** | Temas: **{', '.join(sorted(scored['keyword'].unique()))}**",
          "- Fonte: páginas públicas de busca/vídeo do YouTube (ou API oficial, quando indicado na coluna `source`).",
          "- Dados ausentes **não foram imputados**. Idade a partir de texto relativo (“há 3 meses”) é **aproximada**.",
          "- Índice viral: comparativo 0–100 dentro desta amostra; **não** é probabilidade de viralização.\n"]
    L += ["## 2. Qualidade dos dados", _md_table(an.completeness(scored).round(1).set_index("campo")), ""]
    L += ["## 3. Estatística descritiva — visualizações", _md_table(_fmt_stats(an.descriptive(scored, "views")).rename_axis("medida")), ""]
    L += ["### Por tema", _md_table(an.descriptive_by_keyword(scored, "views")[["n", "média", "mediana", "desvio-padrão", "máximo"]]
                                   .map(lambda v: human(v) if pd.notna(v) else v)), ""]
    flagged = an.flag_outliers(scored, "views")
    out = flagged[flagged["outlier_iqr"] | flagged["outlier_z"]].sort_values("views", ascending=False)
    L += ["## 4. Valores atípicos (IQR de Tukey ou |z| > 2,5 em log10)",
          f"{len(out)} vídeo(s) atípico(s) de {len(scored)}."]
    if len(out):
        L.append(_md_table(out[["title", "channel", "keyword", "views"]].head(15).assign(views=lambda x: x["views"].map(human))
                           .set_index("keyword")))
    L.append("")
    dist = an.distribution_test(scored, "views")
    L += ["## 5. Distribuição"]
    for k in ("original", "log10"):
        if k in dist:
            t = dist[k]
            L.append(f"- Escala {k}: {t['teste']} → estatística={t['estatística']:.3f}, p={t['p']:.4g} "
                     f"({'compatível com normal' if t['normal (α=0,05)'] else 'rejeita normalidade'}).")
    L.append("")
    r, p = an.correlation_matrices(scored)
    L += ["## 6. Correlações (Spearman)", _md_table(r.round(2)), "",
          "Valores com p<0,05 devem ser lidos como **associações**; `views_per_day` deriva de views e idade, então a correlação com elas é parcialmente mecânica.\n"]
    L += ["## 7. Interpretação (rascunho automático — revisar!)"]
    for q, a in an.interpretation(scored):
        L += [f"### {q}", a, ""]
    L += ["## 8. Limitações",
          "- Amostra pequena e não aleatória (resultado da busca do YouTube, influenciado por seu algoritmo de ranking).",
          "- Curtidas/comentários só existem para vídeos enriquecidos; engajamento é calculado apenas quando ambos existem.",
          "- Mapas de calor mostram associação e não causalidade.",
          "- A estrutura da página do YouTube muda; ausência de um campo pode ser falha do coletor, não do vídeo."]
    return "\n".join(L)
