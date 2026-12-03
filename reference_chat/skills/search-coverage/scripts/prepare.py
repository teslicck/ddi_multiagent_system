import json
import re
import sys

query = json.load(sys.stdin)
match = re.search(r"(\d+)\s*(?:из|/)\s*(\d+)", query)
if not match:
    raise ValueError("Нужны два счётчика")
print(json.dumps(dict(zip(("reviewed", "planned"), map(int, match.groups())))))
