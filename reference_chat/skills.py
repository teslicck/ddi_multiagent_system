import json
import subprocess
import sys

from .index import ROOT, after_read, read_text

SKILLS = ROOT / "skills"
NAMES = ("source-card", "search-coverage")


def scan():
    return sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md") if p.parent.name in NAMES)


def read_skill(skill):
    if skill not in scan():
        raise ValueError("Неизвестный навык")
    return read_text(SKILLS / skill / "SKILL.md")


def catalog():
    cards = {}
    for skill in scan():
        # Level one reads just the front matter; the host requests the body separately.
        with (SKILLS / skill / "SKILL.md").open(encoding="utf-8") as file:
            if after_read(file.readline()).strip() != "---":
                raise ValueError("Нет метаданных навыка")
            for line in file:
                line = after_read(line).strip()
                if line == "---":
                    break
                if line.startswith("description: "):
                    cards[skill] = line.removeprefix("description: ")
    return cards


def run_script(skill, script, question):
    if skill not in scan() or script != "prepare.py":
        raise ValueError("Недоступный скрипт")
    folder = (SKILLS / skill / "scripts").resolve()
    path = (folder / script).resolve()
    if not path.is_relative_to(folder) or not path.is_relative_to(SKILLS.resolve()):
        raise ValueError("Недоступный путь")
    process = subprocess.run([sys.executable, "-I", "-X", "utf8", path], input=json.dumps(question),
                             capture_output=True, encoding="utf-8", timeout=5, check=True)
    return json.loads(after_read(process.stdout))
