"""Бонус. Окно из четырёх пар и окно с кратким состоянием по результатам планировщика."""
import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from experiment_api import laboratory, save
import rag
import storage
from trial import clean_output, observe, settings, totals, unchanged
import venue

INTERLUDE = ("Где выдают бейдж?", "В какое время кофе?", "Во сколько закрывается гардероб?",
             "Будут ли видеозаписи выступлений?")
CASES = {
    "keep": ("Мне доступны только трансляции с 16:00. Что посоветуете по анализу данных?",
             "А теперь порекомендуй один доклад из секции «Поиск» с учётом моих условий.",
             "онлайн", "16:00", "23:59"),
    "change": ("Я могу присутствовать только в зале до 11:00. Что есть по численным методам?",
               "Планы изменились. Теперь смогу только онлайн с 15:00. Посоветуй один доклад из секции «Поиск».",
               "онлайн", "15:00", "23:59"),
}


class Preference:
    """Состояние живёт один диалог. Берём только типизированные фильтры успешного подбора."""
    def __init__(self):
        self.filters = {}
        self.base = rag.dialogue

    def remember(self, turn):
        if turn["status"] != "answer" or not any(i.startswith("talk-") for i in turn["sources"]):
            return
        for call in turn["calls"]:
            filters = call.get("filters", {})
            if filters.get("scope") == "rules":
                continue
            if "attendance" in filters:
                self.filters["attendance"] = filters["attendance"]
            if "before" in filters or "after" in filters:
                self.filters.update(after=filters.get("after", "00:00"), before=filters.get("before", "23:59"))

    def prompt(self, message, history):
        context = self.base(message, history)
        if self.filters:
            context[0]["content"] += ("\nДля рекомендаций помни условия участника. "
                                      "Новые явно указанные условия заменяют прежние. "
                                      "Не применяй их к правилам. " + json.dumps(self.filters, ensure_ascii=False))
        return context


def correct(turn, talks, mode, start, end):
    ids = turn["sources"]
    if turn["status"] != "answer" or not ids or not all(i in talks for i in ids):
        return False
    return all(t["track"] == "Поиск" and t["format"] in (mode, "гибрид")
               and start <= t["start"] < end and t["title"].casefold() in turn["text"].casefold()
               and t["start"] in turn["text"] for t in (talks[i] for i in ids))


async def run(lab, case, strategy):
    first, last, mode, start, end = CASES[case]
    lab.reset(217, "off")
    memory = Preference()
    turns = []
    with storage.connect() as db:
        talks = venue.talks(db)
    with observe(lab), patch.object(rag, "dialogue", memory.prompt if strategy == "state" else rag.dialogue):
        for i, question in enumerate([first, *INTERLUDE, last], 1):
            used = memory.filters.copy()
            row, _ = await lab.turn(dict(conversation="memory", request_id=str(i), message=question), False)
            row["previous_constraints"] = used
            if strategy == "state":
                memory.remember(row)
            turns.append(row)
            print(case, strategy, i, row["status"], row["sources"], flush=True)
    stats = totals(turns)
    passed = correct(turns[-1], talks, mode, start, end) and all(unchanged(t) for t in turns)
    return dict(case=case, strategy=strategy, expected=[mode, start, end], revision=lab.revision,
                turns=turns, passed=passed, **stats)


async def main(path):
    clean_output(path)
    data = dict(settings=settings("memory_study.py"), runs=[])
    async with laboratory() as lab:
        for case, versions in (("keep", ["window", "state"]), ("change", ["state", "window"])):
            for strategy in versions:
                result = await run(lab, case, strategy)
                data["runs"].append(result)
                save(path, data)
                print(case, strategy, result["passed"], result["prompt_tokens"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    asyncio.run(main(p.parse_args().output))
