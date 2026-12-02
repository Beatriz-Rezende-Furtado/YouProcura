from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

TZ_LOCAL = "America/Sao_Paulo"

COLLECTED_COLS = ["views", "likes", "comments", "title", "channel", "url", "views_text",
                  "published_text", "duration_text", "duration_s", "publish_datetime", "category"]
CALCULATED_COLS = ["age_days", "views_per_day", "engagement", "like_rate", "duration_bucket",
                   "title_format", "pub_weekday", "pub_hour", "viral_score", "viral_class"]

# --------------------------------------------------------------------------- parsing
_MULT = {
    "mil": 1e3, "k": 1e3,
    "mi": 1e6, "milhão": 1e6, "milhao": 1e6, "milhões": 1e6, "milhoes": 1e6, "m": 1e6,
    "bi": 1e9, "bilhão": 1e9, "bilhao": 1e9, "bilhões": 1e9, "bilhoes": 1e9, "b": 1e9,
}
_COUNT_RE = re.compile(
    r"(\d[\d.,\s]*)\s*(bilhões|bilhoes|bilhão|bilhao|milhões|milhoes|milhão|milhao|mil|mi|bi|k|m|b)?(?![a-zà-ú])",
    re.IGNORECASE,
)


def parse_count(text) -> float:
    """'1,2 mi de visualizações' -> 1_200_000 ; '1.234.567 views' -> 1234567 ; sem número -> NaN."""
    if not text or not isinstance(text, str):
        return np.nan
    t = text.lower().replace("\xa0", " ").replace("\u202f", " ")
    m = _COUNT_RE.search(t)
    if not m:
        return np.nan
    num, suffix = m.group(1).strip(), m.group(2)
    if suffix:
        try:
            return float(round(float(num.replace(" ", "").replace(",", ".")) * _MULT[suffix]))
        except ValueError:
            return np.nan
    digits = re.sub(r"\D", "", num)
    return float(digits) if digits else np.nan


_AGE_RE = re.compile(
    r"(\d+)\s*(segundo|minuto|hora|dia|semana|m[eê]s|ano|second|minute|hour|day|week|month|year)", re.I)
_AGE_DAYS = {"segundo": 1 / 86400, "minuto": 1 / 1440, "hora": 1 / 24, "dia": 1, "semana": 7,
             "mes": 30, "ano": 365, "second": 1 / 86400, "minute": 1 / 1440, "hour": 1 / 24,
             "day": 1, "week": 7, "month": 30, "year": 365}


def parse_age_days(text) -> float:
    """'há 3 meses' -> 90 (APROXIMADO: o YouTube só informa a unidade relativa)."""
    if not text or not isinstance(text, str):
        return np.nan
    m = _AGE_RE.search(text)
    if not m:
        return np.nan
    unit = m.group(2).lower().replace("ê", "e")
    return int(m.group(1)) * _AGE_DAYS[unit]


def parse_duration_s(text) -> float:
    """'1:02:03' -> 3723 ; '12:34' -> 754."""
    if not text or not isinstance(text, str):
        return np.nan
    parts = re.findall(r"\d+", text)
    if not parts or ":" not in text:
        return np.nan
    secs = 0
    for p in parts:
        secs = secs * 60 + int(p)
    return float(secs)


# --------------------------------------------------------------------------- palavras-chave
def keyword_key(kw) -> str:
    """Chave de comparação: sem acento, minúscula, espaços únicos ('INteligência  artificial' == 'inteligencia artificial')."""
    t = unicodedata.normalize("NFD", " ".join(str(kw or "").split()))
    return "".join(c for c in t if unicodedata.category(c) != "Mn").casefold()


def normalize_keyword(kw) -> str:
    """Espaços únicos e caixa padronizada: 1ª letra maiúscula, siglas curtas (≤3 letras) em maiúsculas."""
    t = " ".join(str(kw or "").split())
    if not t:
        return t
    if len(t) <= 3:
        return t.upper()
    return t if t.isupper() else t[0].upper() + t[1:].lower()


def canonicalize_keywords(df: pd.DataFrame) -> pd.DataFrame:
    """Junta variações do mesmo assunto (acento/caixa/espaços) sob um único nome.

    O nome escolhido é a variação com mais acentos ('Inteligência artificial' vence 'Inteligencia artificial').
    Vídeos repetidos no mesmo assunto são unidos, preferindo a linha que tem curtidas coletadas.
    """
    if df.empty:
        return df
    df = df.copy()
    labels = df["keyword"].map(normalize_keyword)
    keys = df["keyword"].map(keyword_key)
    best: dict[str, str] = {}
    for k, lab in zip(keys, labels):
        if k not in best or sum(ord(c) > 127 for c in lab) > sum(ord(c) > 127 for c in best[k]):
            best[k] = lab
    df["keyword"] = keys.map(best)
    df = df.assign(_has=df["likes"].notna()).sort_values("_has", ascending=False, kind="stable").drop(columns="_has")
    return df.drop_duplicates(subset=["video_id", "keyword"], keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------- dataframe
BASE_COLUMNS = ["video_id", "keyword", "title", "channel", "url", "views", "views_text",
                "published_text", "age_days", "duration_text", "duration_s", "likes", "comments",
                "publish_datetime", "category", "is_live", "source", "collected_at"]


def build_dataframe(raw: list[dict], keyword: str, source: str = "playwright") -> pd.DataFrame:
    """Converte registros brutos do coletor em DataFrame padronizado."""
    now = datetime.now(timezone.utc)
    rows = []
    for r in raw:
        vid = r.get("video_id")
        if not vid:
            continue
        views_text = r.get("views_text") or ""
        is_live = bool(re.search(r"assistindo|watching|ao vivo", views_text, re.I))
        views = r.get("views")
        if views is None:
            views = np.nan if is_live else parse_count(views_text)   # ao vivo: nº simultâneo, não comparável
        pub_dt = r.get("publish_datetime")
        if pub_dt:
            try:
                age = (now - pd.to_datetime(pub_dt, utc=True).to_pydatetime()).total_seconds() / 86400
            except Exception:
                age = parse_age_days(r.get("published_text"))
        else:
            age = parse_age_days(r.get("published_text"))
        dur_s = r.get("duration_s")
        if dur_s is None:
            dur_s = parse_duration_s(r.get("duration_text"))
        rows.append({
            "video_id": vid, "keyword": normalize_keyword(keyword),
            "title": (r.get("title") or "").strip() or None,
            "channel": (r.get("channel") or "").strip() or None,
            "url": r.get("url") or f"https://www.youtube.com/watch?v={vid}",
            "views": views, "views_text": views_text or None,
            "published_text": r.get("published_text") or None, "age_days": age,
            "duration_text": r.get("duration_text") or None, "duration_s": dur_s,
            "likes": r.get("likes", np.nan), "comments": r.get("comments", np.nan),
            "publish_datetime": pub_dt, "category": r.get("category"),
            "is_live": int(is_live), "source": source, "collected_at": now.isoformat(timespec="seconds"),
        })
    df = pd.DataFrame(rows, columns=BASE_COLUMNS)
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicados, ausentes e inconsistências. Nada é imputado/estimado."""
    if df.empty:
        return df
    df = df.copy()
    df = df.dropna(subset=["video_id"]).drop_duplicates(subset=["video_id", "keyword"], keep="first")
    for c in ["views", "likes", "comments", "duration_s", "age_days"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan                       # valores impossíveis -> ausente
    df.loc[df["duration_s"] == 0, "duration_s"] = np.nan
    # inconsistência: curtidas/comentários maiores que visualizações
    for c in ["likes", "comments"]:
        df.loc[(df[c] > df["views"]) & df["views"].notna(), c] = np.nan
    return df.reset_index(drop=True)


_FORMAT_RULES = [
    ("Tutorial / Aula", r"\b(como|tutorial|aula|curso|passo a passo|aprenda|guia|how to|learn|course|lesson|explained|explica)"),
    ("Lista / Ranking", r"\b(top\s*\d+|\d+\s+(melhores|dicas|ferramentas|motivos|formas|ways|tips|best)|melhores|ranking)\b"),
    ("Review / Comparação", r"\b(review|an[aá]lise|comparativo|vs\.?|versus|testei|teste|test)"),
    ("Notícia / Novidade", r"\b(not[ií]cia|novidade|lan[cç]amento|atualiza[cç][aã]o|news|update|breaking|nova versão|new)\b"),
    ("Entrevista / Podcast", r"\b(entrevista|podcast|cast|debate|conversa|interview|talk)\b"),
    ("Documentário / Explicativo", r"\b(document[aá]rio|hist[oó]ria|o que [eé]|por que|porque|what is|why|documentary)"),
]


def classify_title_format(title) -> str | float:
    if not isinstance(title, str):
        return np.nan
    t = title.lower()
    for name, pat in _FORMAT_RULES:
        if re.search(pat, t):
            return name
    return "Outros"


_WEEKDAYS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
DURATION_LABELS = ["Curto (<4 min)", "Médio (4–20 min)", "Longo (>20 min)"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas CALCULADAS. Só são preenchidas quando todos os insumos existem."""
    if df.empty:
        return df
    df = df.copy()
    age = df["age_days"].clip(lower=1)
    df["views_per_day"] = df["views"] / age
    both = df["likes"].notna() & df["comments"].notna() & (df["views"] > 0)
    df["engagement"] = np.where(both, (df["likes"] + df["comments"]) / df["views"] * 100, np.nan)
    df["like_rate"] = np.where(df["likes"].notna() & (df["views"] > 0), df["likes"] / df["views"] * 100, np.nan)
    df["duration_bucket"] = pd.cut(df["duration_s"], bins=[0, 240, 1200, np.inf],
                                   labels=DURATION_LABELS, right=False).astype(object)
    df["title_format"] = df["title"].map(classify_title_format)
    if "publish_datetime" in df and df["publish_datetime"].notna().any():
        dt = pd.to_datetime(df["publish_datetime"], utc=True, errors="coerce").dt.tz_convert(TZ_LOCAL)
        df["pub_weekday"] = dt.dt.dayofweek.map(lambda i: _WEEKDAYS[int(i)] if pd.notna(i) else np.nan)
        df["pub_hour"] = dt.dt.hour
    else:
        df["pub_weekday"], df["pub_hour"] = np.nan, np.nan
    return df


def human(n) -> str:
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "—"
    n = float(n)
    for lim, suf in [(1e9, " bi"), (1e6, " mi"), (1e3, " mil")]:
        if abs(n) >= lim:
            return f"{n / lim:.1f}{suf}".replace(".", ",")
    return f"{n:,.0f}".replace(",", ".")


def fmt_duration(s) -> str:
    if s is None or pd.isna(s):
        return "—"
    s = int(s)
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"