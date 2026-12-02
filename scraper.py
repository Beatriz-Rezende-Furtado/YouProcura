from __future__ import annotations

import json
import random
import re
import time
from urllib.parse import quote_plus

from bs4 import BeautifulSoup

MAX_RESULTS_HARD_LIMIT = 60
MAX_ENRICH_HARD_LIMIT = 15
SEARCH_URL = "https://www.youtube.com/results?search_query={q}&hl={hl}&gl={gl}"


class BlockedError(RuntimeError):
    """A plataforma apresentou CAPTCHA/bloqueio. A coleta é interrompida, sem contornar."""


def _pause(a: float = 1.5, b: float = 3.0) -> None:
    time.sleep(random.uniform(a, b))


# ----------------------------------------------------------------------- parsing de JSON
def _walk(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            else:
                yield from _walk(v, key)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item, key)


def _text(obj) -> str:
    if not obj:
        return ""
    if "simpleText" in obj:
        return obj["simpleText"]
    return "".join(r.get("text", "") for r in obj.get("runs", []))


def parse_video_renderer(vr: dict) -> dict | None:
    vid = vr.get("videoId")
    if not vid:
        return None
    return {
        "video_id": vid,
        "title": _text(vr.get("title")),
        "channel": _text(vr.get("ownerText") or vr.get("longBylineText")),
        "views_text": _text(vr.get("viewCountText")),
        "published_text": _text(vr.get("publishedTimeText")),
        "duration_text": _text(vr.get("lengthText")),
        "url": f"https://www.youtube.com/watch?v={vid}",
    }


def parse_lockup(lk: dict) -> dict | None:
    """Layout novo (lockupViewModel) — cobre os campos principais."""
    vid = lk.get("contentId")
    if not vid or lk.get("contentType") not in (None, "LOCKUP_CONTENT_TYPE_VIDEO"):
        return None
    md = lk.get("metadata", {}).get("lockupMetadataViewModel", {})
    title = md.get("title", {}).get("content", "")
    rows = md.get("metadata", {}).get("contentMetadataViewModel", {}).get("metadataRows", [])
    parts = [[p.get("text", {}).get("content", "") for p in r.get("metadataParts", [])] for r in rows]
    flat = [t for row in parts for t in row]
    channel = flat[0] if flat else ""
    views_text = next((t for t in flat if re.search(r"visualiza|views|watching|assistindo", t, re.I)), "")
    published = next((t for t in flat if re.search(r"\b(h[áa]|ago)\b", t, re.I)), "")
    dur = ""
    for b in _walk(lk, "thumbnailBadgeViewModel"):
        if re.fullmatch(r"\d+(:\d{2}){1,2}", (b.get("text") or "").strip()):
            dur = b["text"].strip()
            break
    return {"video_id": vid, "title": title, "channel": channel, "views_text": views_text,
            "published_text": published, "duration_text": dur,
            "url": f"https://www.youtube.com/watch?v={vid}"}


def extract_from_json(data) -> list[dict]:
    out = []
    for vr in _walk(data, "videoRenderer"):
        if (r := parse_video_renderer(vr)):
            out.append(r)
    for lk in _walk(data, "lockupViewModel"):
        if (r := parse_lockup(lk)):
            out.append(r)
    return out


def extract_from_dom(html: str) -> list[dict]:
    """Plano B: lê o HTML renderizado com BeautifulSoup (layout clássico ytd-video-renderer)."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for el in soup.select("ytd-video-renderer"):
        a = el.select_one("a#video-title")
        if not a or not a.get("href"):
            continue
        m = re.search(r"[?&]v=([\w-]{11})", a["href"])
        if not m:
            continue
        spans = [s.get_text(strip=True) for s in el.select("#metadata-line span")]
        views_text = next((s for s in spans if re.search(r"visualiza|views|assistindo|watching", s, re.I)), "")
        published = next((s for s in spans if re.search(r"\b(h[áa]|ago)\b", s, re.I)), "")
        ch = el.select_one("ytd-channel-name a")
        dur = el.select_one("ytd-thumbnail-overlay-time-status-renderer")
        out.append({
            "video_id": m.group(1), "title": a.get("title") or a.get_text(strip=True),
            "channel": ch.get_text(strip=True) if ch else "", "views_text": views_text,
            "published_text": published, "duration_text": dur.get_text(strip=True) if dur else "",
            "url": f"https://www.youtube.com/watch?v={m.group(1)}"})
    return out


# ----------------------------------------------------------------------- navegador
def _handle_consent(page) -> None:
    """Fecha o aviso de cookies como qualquer usuário faria (escolhendo 'rejeitar')."""
    if "consent." in page.url:
        for label in ("Rejeitar tudo", "Reject all"):
            btn = page.locator(f'button:has-text("{label}")').first
            if btn.count():
                btn.click()
                page.wait_for_load_state("domcontentloaded")
                return


def _check_blocked(page) -> None:
    url = page.url
    html = page.content()[:200_000].lower()
    if "/sorry/" in url or "g-recaptcha" in html or "unusual traffic" in html or "tráfego incomum" in html:
        raise BlockedError("O YouTube apresentou CAPTCHA/bloqueio. A coleta foi interrompida "
                           "(não é permitido contornar). Aguarde e tente mais tarde ou use a API oficial.")


def _enrich_watch_page(page, video: dict) -> None:
    """Abre a página pública do vídeo e tenta ler data de publicação, categoria, curtidas e comentários."""
    page.goto(video["url"], wait_until="domcontentloaded", timeout=45_000)
    _check_blocked(page)
    page.wait_for_timeout(2500)
    info = page.evaluate("""() => {
        const m = window.ytInitialPlayerResponse?.microformat?.playerMicroformatRenderer || {};
        return {publish: m.publishDate || m.uploadDate || null, category: m.category || null,
                likeCount: m.likeCount || null};
    }""")
    video["publish_datetime"] = info.get("publish")
    video["category"] = info.get("category")
    html = page.content()
    likes = info.get("likeCount")
    if not likes:
        m = re.search(r'"likeCount"\s*:\s*"?(\d+)"?', html)
        likes = m.group(1) if m else None
    if likes:
        video["likes"] = float(likes)
    try:   # comentários carregam só depois de rolar a página
        page.mouse.wheel(0, 1500)
        page.wait_for_selector("ytd-comments-header-renderer #count", timeout=6000)
        txt = page.locator("ytd-comments-header-renderer #count").first.inner_text()
        from processing import parse_count
        c = parse_count(txt)
        if c == c:
            video["comments"] = c
    except Exception:
        pass   # comentários desativados/indisponíveis -> ausente


def collect(keyword: str, max_results: int = 30, headless: bool = True, hl: str = "pt-BR",
            gl: str = "BR", enrich_top: int = 0, log=lambda msg: None) -> list[dict]:
    """Pesquisa `keyword` na página pública de busca e devolve registros brutos."""
    from playwright.sync_api import sync_playwright

    max_results = max(1, min(int(max_results), MAX_RESULTS_HARD_LIMIT))
    enrich_top = max(0, min(int(enrich_top), MAX_ENRICH_HARD_LIMIT))
    found: dict[str, dict] = {}
    captured: list = []

    def add(records):
        for r in records:
            found.setdefault(r["video_id"], r)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        ctx = browser.new_context(locale=hl, viewport={"width": 1366, "height": 900})
        page = ctx.new_page()

        def on_response(resp):
            if "/youtubei/v1/search" in resp.url:
                try:
                    captured.append(resp.json())
                except Exception:
                    pass

        page.on("response", on_response)
        try:
            log(f"Abrindo busca pública: {keyword!r}")
            page.goto(SEARCH_URL.format(q=quote_plus(keyword), hl=hl.split("-")[0], gl=gl),
                      wait_until="domcontentloaded", timeout=45_000)
            _handle_consent(page)
            _check_blocked(page)
            page.wait_for_selector("ytd-video-renderer, yt-lockup-view-model", timeout=25_000)
            _pause()

            add(extract_from_json(page.evaluate("window.ytInitialData")))
            for i in range(8):                                   # no máx. 8 rolagens
                if len(found) >= max_results:
                    break
                log(f"Rolando a página ({i + 1}/8) — {len(found)} vídeos")
                page.mouse.wheel(0, 5000)
                _pause(2.0, 3.5)
                _check_blocked(page)
                while captured:
                    add(extract_from_json(captured.pop(0)))
            if len(found) < 3:                                   # plano B: DOM renderizado
                log("JSON sem resultados; tentando leitura do HTML renderizado")
                add(extract_from_dom(page.content()))

            videos = list(found.values())[:max_results]
            for v in videos[:enrich_top]:
                log(f"Lendo página pública do vídeo {v['video_id']}")
                _pause(2.5, 4.5)
                try:
                    _enrich_watch_page(page, v)
                except BlockedError:
                    raise
                except Exception as exc:                          # falha isolada não derruba a coleta
                    log(f"  (sem detalhes para {v['video_id']}: {exc.__class__.__name__})")
            return videos
        finally:
            browser.close()
