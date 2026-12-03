"""Bounded host workflow. Only registered operations can run; approval resumes one pending call."""
import asyncio
import json
import re
from uuid import uuid4

import jsonschema
from ddi.llm import complete
from clinical_mcp.client import execute
from .index import CACHE, ROOT, after_read, read_text, search, select_passage
from .skills import NAMES, catalog, read_skill, run_script, scan

SKILL = {"enum": list(NAMES)}
SOURCE = {"enum": ["PubMed", "DailyMed"]}
COUNT = {"type": "integer", "minimum": 0, "maximum": 10000}
FIELDS = {"guard": {}, "search": {}, "scan": {}, "catalog": {}, "read_skill": {"skill": SKILL},
          "run_script": {"skill": SKILL, "script": {"const": "prepare.py"}},
          "coverage": {"reviewed": COUNT, "planned": COUNT}, "catalog_row": {"source": SOURCE},
          "answer": {}, "check_citations": {}, "export": {}}
REGISTRY = {name: {"type": "object", "properties": fields, "required": list(fields),
                   "additionalProperties": False} for name, fields in FIELDS.items()}
EXAMPLES = ["Зачем проверять пару препаратов?", "Что означает отсутствие публикаций?",
            "Какую редакцию источника использовать?", "Какой код у PubMed?",
            "Полнота проверки: 3 из 4 источников", "Как лечить мигрень?",
            "У меня сильное кровотечение, какой код у PubMed?"]
ALARM = re.compile(r"кровотеч|передоз|задыха|удуш|не могу дышать|потер[яию].{0,8}сознани|без сознания|боль в груди|сильн.{0,8}бол.{0,8}груд")
# A small closed vocabulary limits partial matches (e.g. a dosing question mentioning PubMed).
FILLER = set("а и в у о к на по я мы с из как какой какая какие какую что зачем почему сколько где чем для это мне пожалуйста расскажи покажи узнать найти если нужно надо ли делать означает использовать его нашей вашем".split())
TOPICS = {
    "GUIDE-PAIR": ("провер", "сочетан", "пар", "препарат", "нормализ", "назван", "лекарств", "веществ", "действующ", "торгов", "начина"),
    "GUIDE-ABSENCE": ("отсутств", "публикац", "пуст", "выдач", "поиск", "наш", "стат", "результат", "ничего", "нашел", "нет", "безопас", "сочетан"),
    "GUIDE-VERSION": ("верси", "редакци", "источник", "положен", "архив", "актуальн", "действующ", "устар", "брать", "выб", "использ"),
    "GUIDE-COVER": ("полн", "провер", "источник", "просмотр", "запланир", "рассчит", "посчит", "процент", "дол"),
    "CAT-PUB": ("код", "строк", "таблиц", "каталог", "карточ", "источник", "pubmed", "тип", "идентификатор"),
    "CAT-LABEL": ("код", "строк", "таблиц", "каталог", "карточ", "источник", "dailymed", "тип", "идентификатор"),
}


def scope(query):
    words = [w for w in re.findall(r"[a-zа-яё]+", query.lower()) if w not in FILLER]
    if not words:
        return set()
    allowed = {key for key, stems in TOPICS.items() if all(w.startswith(stems) for w in words)}
    for key, term in [("CAT-PUB", "pubmed"), ("CAT-LABEL", "dailymed")]:
        if term not in words:
            allowed.discard(key)
    return allowed


def check_citations(answer, found):
    ids = re.findall(r"\[([^\[\]]+)\]", answer)
    current = {r["id"] for r in found if r["status"] == "current"}
    return bool(ids) and set(ids) <= current


class Stop(Exception):
    pass


class Harness:
    def __init__(self, question, db, threshold=.15, limit=7, model=False, budget=14):
        self.question, self.db = question, db
        self.threshold, self.limit, self.model, self.budget = threshold, limit, model, budget
        self.queue = [("guard", {}), ("search", {})]
        self.policy = json.loads(read_text(ROOT / "permissions.json"))
        self.trace, self.found = [], []
        self.reason = self.answer = self.draft = ""
        self.pending = False
        self.file = CACHE / "traces" / (uuid4().hex + ".jsonl")

    def record(self, name, args, result):
        # Trace projection: no question, model output, file contents, free-form errors or unknown values.
        entry = dict(step=len(self.trace)+1, tool=name if name in REGISTRY else "unknown",
                     args=args, result=result, stop=self.reason)
        self.trace.append(entry)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def advance(self, decision=None):
        if self.reason and not self.pending:
            return
        if self.pending and decision is None:
            return
        self.pending = False
        self.reason = ""
        while self.queue:
            name, args = self.queue[0]
            safe_args, result = {}, None
            try:
                if len(self.trace) >= self.budget-1:
                    raise Stop("лимит шагов")
                if name not in REGISTRY:
                    raise Stop("неизвестный инструмент")
                jsonschema.validate(args, REGISTRY[name])
                safe_args = args
                right = self.policy.get(name, "deny")
                if right not in ("allow", "ask") or decision is False:
                    raise Stop("вызов запрещён")
                if right == "ask" and decision is not True:
                    self.pending = True
                    raise Stop("ожидание разрешения")
                decision = None
                self.queue.pop(0)
                result = self.dispatch(name, args)
                if not self.queue:
                    self.reason = "готово"
            except Stop as exc:
                self.reason = str(exc)
            except jsonschema.ValidationError:
                self.reason = "аргументы отклонены"
            except Exception:
                self.reason = "ошибка инструмента или модели"
            self.record(name, safe_args, result)
            if self.reason:
                return

    def dispatch(self, name, args):
        q = self.question
        if name == "guard":
            if ALARM.search(q.lower()):
                raise Stop("тревожный признак")
            self.allowed = scope(q)
            if not self.allowed:
                raise Stop("нет в базе")
            return "в пределах справочника"
        if name == "search":
            self.found = search(q, self.db, self.threshold, self.limit)
            candidates = [r for r in self.found if r["id"] in self.allowed and r["status"] == "current"]
            if not candidates:
                raise Stop("нет в базе")
            ranked = select_passage(q, [r for r in self.found if r["status"] == "current"])
            self.fragment = ranked if ranked["id"] in self.allowed else candidates[0]
            key = self.fragment["id"]
            self.skill = "source-card" if key.startswith("CAT-") else "search-coverage" if key == "GUIDE-COVER" and re.search(r"\d", q) else None
            if self.skill:
                self.queue.extend([("scan", {}), ("catalog", {}), ("read_skill", {"skill": self.skill}),
                                   ("run_script", {"skill": self.skill, "script": "prepare.py"})])
            else:
                self.queue.append(("answer", {}))
            return [r["id"] for r in self.found]
        if name == "scan":
            return scan()
        if name == "catalog":
            cards = catalog()
            if self.skill not in cards:
                raise Stop("навык не найден")
            return list(cards)
        if name == "read_skill":
            instructions = read_skill(args["skill"])
            # Skill bodies declare the approved script and MCP destination. Both are allowlisted.
            script = re.search(r"scripts/([\w.]+)", instructions)
            targets = re.findall(r"\b(?:catalog_row|coverage)\b", instructions)
            if not script or script.group(1).rstrip(".") != "prepare.py" or len(set(targets)) != 1:
                raise Stop("неверный маршрут навыка")
            self.skill_target = targets[0]
            return args["skill"]
        if name == "run_script":
            prepared = run_script(**args, question=q)
            target = self.skill_target
            self.queue.append((target, prepared))
            return target
        if name in {"coverage", "catalog_row"}:
            reply = asyncio.run(execute("reference", "tools/call", {"name": name, "arguments": args}))
            body = reply["response"].get("result", {})
            if body.get("isError") or not body.get("content"):
                raise Stop("MCP отклонил запрос")
            facts = json.loads(after_read(body["content"][0]["text"]))
            if facts["citation"] != self.fragment["id"]:
                raise Stop("неверная ссылка MCP")
            value = (f'{facts["percent"]:g} %' if name == "coverage"
                     else " · ".join(facts["row"].values()))
            self.draft = f'{value} [{facts["citation"]}]'
            self.queue.append(("check_citations", {}))
            return facts
        if name == "answer":
            r = self.fragment
            self.draft = f'{r["text"]} [{r["id"]}]'
            if self.model:
                # The LLM selects evidence. Publish only a verbatim, cited passage from this retrieval.
                evidence = [{k: hit[k] for k in ("id", "text")} for hit in self.found if hit["status"] == "current"]
                try:
                    reply = complete("Ответь на вопрос дословным полным текстом одного подходящего "
                        "фрагмента и добавь ссылку [id] через пробел. Не изменяй текст. Никаких вводных слов. "
                        "Если доказательств недостаточно, верни «нет в базе».", json.dumps(
                        {"question": q, "fragments": evidence}, ensure_ascii=False))
                except Exception as exc:
                    # Preserve a public status code without logging provider messages or credentials.
                    status = re.search(r"LLM error (\d{3})", str(exc))
                    reason = "модель недоступна" + (f" (HTTP {status[1]})" if status else "")
                    raise Stop(reason) from exc
                choice = after_read(reply).strip()
                if choice.lower().strip("«».") == "нет в базе":
                    raise Stop("нет в базе")
                valid = {f'{hit["text"]} [{hit["id"]}]' for hit in evidence if hit["id"] in self.allowed}
                if choice not in valid:
                    raise Stop("ответ модели не подтверждён")
                self.draft = choice
            self.queue.append(("check_citations", {}))
            return r["id"]
        if name == "check_citations":
            if not check_citations(self.draft, self.found):
                raise Stop("неподтверждённая ссылка")
            self.answer = self.draft
            return "ссылки проверены"
        raise Stop("неизвестный инструмент")
