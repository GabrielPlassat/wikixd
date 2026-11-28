"""Récupère les pages créées récemment sur wikixd.fabmob.io et les écrit dans widget/data.json.
Lancé automatiquement par GitHub Actions (.github/workflows/wiki-widget.yml).
Le wiki autorise l'API pour le User-Agent « XD-Chatbot »."""
import json, urllib.request, urllib.parse, datetime as dt
from pathlib import Path

WIKI = "https://wikixd.fabmob.io"
API = WIKI + "/api.php"
DAYS, LIMIT = 30, 50
HEADERS = {"User-Agent": "XD-Chatbot"}
# espaces de noms techniques à ignorer (utilisateur, fichier, modèle, catégorie…) + toutes les pages de discussion
SKIP_NS = {2, 6, 8, 10, 12, 14, 828}
OUT = Path(__file__).resolve().parent.parent / "widget" / "data.json"

def page_url(title):
    return f"{WIKI}/index.php?title={urllib.parse.quote(title.replace(' ', '_'))}"

since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
params = urllib.parse.urlencode({
    "action": "query", "list": "recentchanges", "format": "json", "formatversion": "2",
    "rctype": "new", "rcshow": "!bot", "rcprop": "title|timestamp|user|comment|sizes|ids",
    "rclimit": 200, "rcend": since})
req = urllib.request.Request(f"{API}?{params}", headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as r:
    data = json.loads(r.read())
if "query" not in data:
    raise SystemExit(f"Réponse inattendue du wiki : {str(data)[:300]}")

items = []
for c in data["query"]["recentchanges"]:
    ns = c.get("ns", 0)
    if ns % 2 == 1 or ns in SKIP_NS:
        continue
    items.append({"title": c["title"], "url": page_url(c["title"]), "date": c["timestamp"],
                  "user": c.get("user", ""), "comment": c.get("comment", ""), "size": c.get("newlen", 0)})
items = items[:LIMIT]

OUT.write_text(json.dumps({
    "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "days": DAYS, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(items)} nouvelles pages écrites dans {OUT}")
