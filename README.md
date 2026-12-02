# YouTube Viral Intelligence

Aplicação Python + Streamlit que pesquisa assuntos na busca pública do YouTube (Playwright + BeautifulSoup),
organiza os dados (Pandas/NumPy/SQLite), aplica estatística (SciPy) e apresenta gráficos, mapa de calor,
ranking e um índice comparativo de potencial viral (0–100).

## Instalação e execução
```bash
pip install -r requirements.txt
playwright install chromium
streamlit run app.py
```
Na barra lateral: informe ≥ 3 assuntos (ex.: `Inteligência Artificial, Python, Investimentos`) e clique em **Coletar e analisar**.

## Estrutura
| Arquivo | Função |
|---|---|
| `app.py` | Dashboard (Visão geral, Ranking, Estatística, Mapa de calor, Oportunidades, Interpretação, Dados/Relatório) |
| `scraper.py` | Consulta pública com Playwright; JSON interno da página + plano B com BeautifulSoup; para em caso de CAPTCHA |
| `api_collector.py` | Fonte opcional via API oficial (curtidas/comentários confiáveis) |
| `processing.py` | Parsing ("1,2 mi", "há 3 meses", "1:02:03"), limpeza, colunas calculadas |
| `analysis.py` | SciPy: descritiva, atípicos, Spearman, normalidade, Mann-Whitney/Kruskal; índice viral; oportunidades |
| `charts.py` | Gráficos Plotly e mapas de calor |
| `database.py` | SQLite |
| `report.py` | Relatório estatístico em Markdown (botão na aba "Dados & relatório") |
| `tests/` | Testes dos parsers/pipeline e gerador de banco **sintético** (só para testar a interface) |

## Índice de potencial viral (0–100)
Média ponderada de: percentil de visualizações (25%), velocidade views/dia (25%), engajamento (20%),
recência `exp(-idade/180)` (10%) e desempenho relativo à mediana do tema `r/(r+1)` (20%).
Componente ausente → pesos renormalizados (nada é estimado). Classes: <25 Baixo, <50 Moderado, <75 Alto, ≥75 Muito alto.
É um índice **relativo à amostra**, não uma probabilidade.

## Dados: coletado × ausente × calculado
- Busca pública: título, canal, URL, views, idade relativa ("há 3 meses", **aproximada**), duração.
- Curtidas, comentários, data exata e categoria: só com "Ler página do vídeo" (melhor esforço) ou API oficial.
- Engajamento = (curtidas + comentários) / views × 100, apenas se ambos existirem.

## Ética e limites
Somente páginas públicas; sem login; limite de 60 resultados e pausas aleatórias; interrompe diante de CAPTCHA.
Os Termos de Serviço do YouTube restringem acesso automatizado — use em pequena escala, para estudo.
O HTML do YouTube muda: se a coleta voltar vazia, ajuste os `parse_*` em `scraper.py`.

## Antes de entregar
1. Colete ≥ 3 assuntos reais (o app **não** vem com dados reais) e exporte o relatório.
2. Revise a aba "Interpretação" (é rascunho) e escreva as respostas do grupo.
3. Monte a apresentação com os gráficos do dashboard.
