from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from processing import BASE_COLUMNS, clean

DB_DEFAULT = "youtube_viral.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT NOT NULL, keyword TEXT NOT NULL, title TEXT, channel TEXT, url TEXT,
    views REAL, views_text TEXT, published_text TEXT, age_days REAL,
    duration_text TEXT, duration_s REAL, likes REAL, comments REAL,
    publish_datetime TEXT, category TEXT, is_live INTEGER, source TEXT, collected_at TEXT,
    PRIMARY KEY (video_id, keyword)
)"""


def _conn(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute(_SCHEMA)
    return con


def save_videos(df: pd.DataFrame, path: str = DB_DEFAULT) -> int:
    if df.empty:
        return 0
    data = df[BASE_COLUMNS].astype(object).where(df[BASE_COLUMNS].notna(), None)
    placeholders = ",".join("?" * len(BASE_COLUMNS))
    with _conn(path) as con:
        con.executemany(f"INSERT OR REPLACE INTO videos ({','.join(BASE_COLUMNS)}) VALUES ({placeholders})",
                        data.itertuples(index=False, name=None))
    return len(data)


def load_videos(path: str = DB_DEFAULT, keywords: list[str] | None = None) -> pd.DataFrame:
    with _conn(path) as con:
        df = pd.read_sql_query("SELECT * FROM videos", con)
    if df.empty:
        return df
    if keywords:
        df = df[df["keyword"].isin(keywords)]
    return clean(df)


def list_keywords(path: str = DB_DEFAULT) -> list[str]:
    with _conn(path) as con:
        return [r[0] for r in con.execute("SELECT DISTINCT keyword FROM videos ORDER BY keyword")]


def delete_keyword(keyword: str, path: str = DB_DEFAULT) -> None:
    with _conn(path) as con:
        con.execute("DELETE FROM videos WHERE keyword = ?", (keyword,))
