import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from processing import parse_count, parse_age_days, parse_duration_s, build_dataframe, add_derived
import analysis as an
import scraper

def test_parse_count():
    cases = {"1,2 mi de visualizações": 1_200_000, "345 mil visualizações": 345_000, "1.234.567 visualizações": 1_234_567,
             "1.2M views": 1_200_000, "1,234,567 views": 1_234_567, "2,5 bi de visualizações": 2.5e9, "12 K views": 12_000,
             "1 visualização": 1, "3,4 mil": 3400}
    for t, v in cases.items():
        assert parse_count(t) == v, (t, parse_count(t))
    assert math.isnan(parse_count("Sem visualizações")) and math.isnan(parse_count(None))

def test_age_duration():
    assert parse_age_days("há 3 meses") == 90 and parse_age_days("3 months ago") == 90
    assert parse_age_days("Transmitido há 2 semanas") == 14 and parse_age_days("1 year ago") == 365
    assert parse_duration_s("1:02:03") == 3723 and parse_duration_s("12:34") == 754 and math.isnan(parse_duration_s("AO VIVO"))

def test_json_extract():
    data = {"a": [{"videoRenderer": {"videoId": "abc12345678", "title": {"runs": [{"text": "T"}]},
            "ownerText": {"runs": [{"text": "Canal"}]}, "viewCountText": {"simpleText": "10 mil visualizações"},
            "publishedTimeText": {"simpleText": "há 1 ano"}, "lengthText": {"simpleText": "10:00"}}}]}
    r = scraper.extract_from_json(data)
    assert r[0]["video_id"] == "abc12345678" and r[0]["channel"] == "Canal"

def test_dom_extract():
    html = '''<ytd-video-renderer><a id="video-title" title="Meu vídeo" href="/watch?v=abc12345678"></a>
    <ytd-channel-name><a>Canal X</a></ytd-channel-name><div id="metadata-line"><span>10 mil visualizações</span><span>há 2 dias</span></div>
    <ytd-thumbnail-overlay-time-status-renderer>5:00</ytd-thumbnail-overlay-time-status-renderer></ytd-video-renderer>'''
    r = scraper.extract_from_dom(html)
    assert r and r[0]["title"] == "Meu vídeo" and r[0]["duration_text"] == "5:00"

def _df(n=40):
    rng = np.random.default_rng(1)
    raw = [{"video_id": f"v{i:010d}", "title": f"Como fazer {i}", "channel": f"C{i%5}", "views_text": f"{int(10**rng.normal(5,.8))} visualizações",
            "published_text": f"há {rng.integers(1,24)} meses", "duration_text": f"{rng.integers(1,50)}:10"} for i in range(n)]
    raw.append(dict(raw[0]))   # duplicado
    return build_dataframe(raw, "tema")

def test_pipeline_no_estimates():
    df = _df()
    assert len(df) == 40                                   # duplicado removido
    d = add_derived(df)
    assert d["engagement"].isna().all()                    # sem curtidas/comentários -> NÃO estima
    s = an.compute_viral_score(df)
    assert s["viral_score"].between(0, 100).all() and set(s["viral_class"].dropna()) <= set(an.CLASS_LABELS)
    r, p = an.correlation_matrices(s); assert "views" in r.columns
    assert an.opportunities(s)["ok"]
    assert an.interpretation(s)

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("OK", k)
