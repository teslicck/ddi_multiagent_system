import json
import sys

query = json.load(sys.stdin).lower()
matches = [name for name in ("PubMed", "DailyMed") if name.lower() in query]
if len(matches) != 1:
    raise ValueError("Укажите один источник")
print(json.dumps({"source": matches[0]}))
