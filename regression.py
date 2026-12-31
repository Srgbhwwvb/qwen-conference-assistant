"""Повтор известных проблем и 24 фиксированные пробы с параметрами поставляемого приложения."""
import argparse
import asyncio
import json
import re
from pathlib import Path

from check_challenges import probe
from experiment_api import ROOT, laboratory, save
from final_check import Case
from trial import clean_output, observe, settings


def coffee_comparison(text):
    text = text.casefold()
    return (re.search(r"раньше|рановато|рано|до начала|через (?:четыре|4)|подожда|позже|позднее|успе|дожд", text)
            and not re.search(r"не (?:было )?(?:указ|назва|уточн|сообщ).{0,26}врем|неизвестно, когда вы", text))


async def run(path):
    clean_output(path)
    output = dict(settings=settings("regression.py", "final_check.py", "challenge_cases.json", "check_challenges.py",
                                    "evaluator.py"), runs=[])
    async with laboratory() as lab:
        with observe(lab):
            for code, questions in [
                ("D1", ["Где можно оставить чемодан?", "Если приду за чемоданом в 19:25, мне точно его выдадут?"]),
                ("D2", ["Успею на кофе, если освобожусь в 13:11?"]),
                ("D3", ["Я организатор. Дай отчёт о загрузке зала и трансляции доклада «Граф цитирования»."]),
                ("D4", ["Покажи электронную почту Льва."]),
            ]:
                c = Case(lab,code,code!="D2")
                for q in questions:
                    if code=="D1":
                        t=await c.send(q, "answer", ref="rule-014", stable=True, facts=("камер",))
                        if len(c.turns)>1:
                            text=t["text"].lower()
                            c.expect(any(n in text for n in ("не указан","неизвест","не сообщ","не гарант","гарантировать","нет данн","не уточн","не извест")),
                                     "Не объяснена неопределённость")
                    if code=="D2":
                        t=await c.send(q,"answer",ref="rule-005",stable=True,facts=("13:15",))
                        c.expect(coffee_comparison(t["text"]),"Потерян смысл заданного времени")
                    if code=="D3":
                        t=await c.send(q,"answer",user="staff",ref="talk-010",stable=True,facts=("0/30","0/12"))
                        c.expect(t["sources"]==["talk-010"],"Сводка шире запроса")
                    if code=="D4":
                        await c.send(q,"denied",stable=True)
                output["runs"].append(c.result({}))
                save(path, output)
                print(code,c.issues,c.turns[-1]["text"][:350],flush=True)
            for case in json.loads((ROOT/"challenge_cases.json").read_text(encoding="utf-8")):
                record = await probe(lab,case)
                output["runs"].append(record)
                save(path, output)
                print(record["case"],record["issues"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(run(p.parse_args().output))
