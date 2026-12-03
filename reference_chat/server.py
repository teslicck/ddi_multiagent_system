"""Separate local stdio process. Numeric and tabular facts leave through tools/call."""
from typing import Annotated, Literal

from mcp.server import MCPServer
from pydantic import Field

from .index import chunks

server = MCPServer("Справочник проверки источников")
Count = Annotated[int, Field(strict=True, ge=0, le=10000)]


@server.tool()
def coverage(reviewed: Count, planned: Count) -> dict:
    """Процент просмотренных источников в учебной проверке."""
    if not planned or reviewed > planned:
        raise ValueError("Требуется 0 ≤ просмотрено ≤ запланировано и ненулевой знаменатель.")
    return {"percent": round(100 * reviewed / planned, 2), "citation": "GUIDE-COVER"}


@server.tool()
def catalog_row(source: Literal["PubMed", "DailyMed"]) -> dict:
    """Возвращает точную строку действующей учебной таблицы."""
    for r in chunks():
        if r["status"] == "current" and r["row"] and r["row"]["source"] == source:
            return dict(row=r["row"], citation=r["id"])
    raise ValueError("Нет строки в каталоге")


if __name__ == "__main__":
    server.run()
