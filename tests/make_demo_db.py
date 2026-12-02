"""Gera um banco SINTÉTICO (demo_synthetic.db) só para testar a interface offline.
NÃO usar como dado de entrega: os valores são inventados."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from processing import build_dataframe
import database as db

rng = np.random.default_rng(7)
fmt_titles = ["Como aprender {k} do zero", "Top 10 dicas de {k}", "{k}: review completo", "O que é {k}? explicado", "Novidades de {k} em 2026", "Podcast sobre {k}"]
path = os.path.join(os.path.dirname(__file__), "demo_synthetic.db")
if os.path.exists(path): os.remove(path)
for kw, scale in [("Inteligência Artificial", 6.2), ("Python", 5.6), ("Investimentos", 5.9)]:
    raw = []
    for i in range(30):
        v = int(10 ** rng.normal(scale, 0.7))
        d = int(rng.integers(30, 1500))
        dt = (np.datetime64("now") - np.timedelta64(d, "D") + np.timedelta64(int(rng.integers(0, 86400)), "s")).astype(str) + "Z"
        raw.append({"video_id": f"{kw[:2]}{i:09d}"[:11].ljust(11, "x"), "title": rng.choice(fmt_titles).format(k=kw),
                    "channel": f"Canal {rng.integers(1, 12)}", "views_text": f"{v:,} visualizações".replace(",", "."),
                    "published_text": f"há {max(1, d // 30)} meses", "duration_text": f"{rng.integers(1, 40)}:{rng.integers(0, 60):02d}",
                    **({"likes": float(v * rng.uniform(.01, .05)), "comments": float(v * rng.uniform(.0005, .004)),
                        "publish_datetime": dt, "category": rng.choice(["Education", "Science & Technology", "Entertainment"])} if i < 15 else {})})
    db.save_videos(build_dataframe(raw, kw, "synthetic"), path)
print("ok", path)
