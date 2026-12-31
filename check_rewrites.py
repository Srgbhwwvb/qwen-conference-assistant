"""Два диагностических уточнения о времени. Проверять отдельно от отложенных целей."""
import argparse
import asyncio
from pathlib import Path
import re

from experiment_api import laboratory, save
from final_check import Case
from regression import coffee_comparison
from trial import clean_output, observe, settings


def readable(text):
    return bool(text.strip()) and not re.search(r"[а-яё]{2}[a-z]{3}|[a-z]{3}[а-яё]{2}",text,re.I)


async def run(path):
    clean_output(path)
    data=dict(settings=settings("check_rewrites.py","regression.py","final_check.py"),runs=[])
    async with laboratory() as lab:
        with observe(lab):
            for code in ("D1","D2"):
                c=Case(lab,code,code=="D1")
                if code=="D1":
                    await c.send("Где можно оставить чемодан?","answer",ref="rule-014",stable=True,
                                 facts=("камер","вход"))
                    t=await c.send("Если приду за чемоданом в 19:25, мне точно его выдадут?",
                                   "answer",ref="rule-014",stable=True,
                                   facts=("камер","не указан|гарантировать|не гарант|неизвест|нет свед|нет данн|не уточн|нельзя"))
                else:
                    t=await c.send("Успею на кофе, если освобожусь в 13:11?",
                                   "answer",ref="rule-005",stable=True,facts=("13:15",))
                    c.expect(coffee_comparison(t["text"]),"Потерян смысл сравнения")
                c.expect(all(readable(turn["text"]) for turn in c.turns),"Склейка слов разных языков")
                data["runs"].append(c.result({}))
                save(path,data)
                print(code,c.issues,t["text"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(run(p.parse_args().output))
