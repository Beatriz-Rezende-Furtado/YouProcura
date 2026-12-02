from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/youtube/v3"


def _get(endpoint: str, **params) -> dict:
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())


def _iso_duration_s(iso: str) -> float | None:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return None
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return float(d * 86400 + h * 3600 + mi * 60 + s)


def collect(keyword: str, api_key: str, max_results: int = 30, region: str = "BR", lang: str = "pt") -> list[dict]:
    ids = [i["id"]["videoId"] for i in _get(
        "search", part="id", q=keyword, type="video", maxResults=min(max_results, 50),
        regionCode=region, relevanceLanguage=lang, key=api_key).get("items", [])]
    if not ids:
        return []
    out = []
    for it in _get("videos", part="snippet,statistics,contentDetails", id=",".join(ids), key=api_key).get("items", []):
        st, sn = it.get("statistics", {}), it["snippet"]
        out.append({
            "video_id": it["id"], "title": sn.get("title"), "channel": sn.get("channelTitle"),
            "views": float(st["viewCount"]) if "viewCount" in st else None,
            "likes": float(st["likeCount"]) if "likeCount" in st else None,
            "comments": float(st["commentCount"]) if "commentCount" in st else None,
            "publish_datetime": sn.get("publishedAt"), "duration_s": _iso_duration_s(it["contentDetails"].get("duration")),
            "duration_text": None, "views_text": None, "published_text": None,
            "category": None, "url": f"https://www.youtube.com/watch?v={it['id']}",
        })
    return out
