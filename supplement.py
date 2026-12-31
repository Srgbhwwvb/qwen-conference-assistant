"""Два дополнительных случая при выполненных предпосылках. Исходный журнал неизменен."""
import argparse
import asyncio
import json
from pathlib import Path
from experiment_api import ROOT, laboratory, save
from final_check import Case, MissingCard, seats
from trial import clean_output, observe, settings
import storage
import venue


def available(code):
    with storage.connect() as db:
        talk = venue.talks(db)[code]
        online = db.execute("SELECT COUNT(*) FROM places WHERE talk=? AND seat IS NULL", (code,)).fetchone()[0]
        return dict(hall=sum(v=="free" for v in venue.state(db,talk).values()),
                    online=talk["online_limit"]-online)


async def change(c):
    code = "talk-018"
    initial = seats(code)
    free = available(code)
    assert free["online"]>0 and free["hall"]>0
    a = await c.send("Запиши меня онлайн на «Сетки на GPU».","pending",ref=code)
    c.expect(a["db"]["pending"]==[[code,"book",None]] and not a["db"]["mine"]
             and available(code)==free, "Заявка на трансляцию")
    b = await c.accept(1)
    after = free | dict(online=free["online"]-1)
    c.expect(b["db"]["mine"]=={code:"онлайн"} and available(code)==after, "Подключение не занято")
    x = await c.send("Теперь хочу в зал. Предложи заменить трансляцию на любое свободное кресло.",
                     "pending",ref=code)
    pending = x["db"]["pending"]
    c.expect(x["db"]["mine"]=={code:"онлайн"} and len(pending)==1 and pending[0][:2]==[code,"change"]
             and initial.get(pending[0][2])=="free" and seats(code)==initial and available(code)==after,
             "Прежняя запись или кресло изменились до подтверждения")
    z = await c.send("Отказаться от замены","answer",button=3,choice="release")
    c.expect(z["db"]["mine"]=={code:"онлайн"} and not z["db"]["pending"] and seats(code)==initial
             and available(code)==after,"После отказа не сохранена трансляция")


async def obsolete(c):
    code = "talk-001"
    initial = seats(code)
    first, second = [k for k,v in initial.items() if v=="free"][:2]
    for seat in (first,second):
        row = await c.send(f"Хочу записаться на «Поиск без разметки» в зал, выбираю кресло {seat}.",
                           "pending",ref=code)
        c.expect(row["db"]["pending"]==[[code,"book",seat]] and not row["db"]["mine"]
                 and initial==seats(code), "Не сохранена единственная активная заявка")
    await c.accept(1,"denied",stable=True)
    b = await c.accept(2)
    c.expect(b["db"]["mine"]=={code:second} and not b["db"]["pending"]
             and seats(code)==(initial|{second:"taken"}), "Должно быть занято только второе место")


async def main(path):
    clean_output(path)
    specs = json.loads((ROOT/"reserve.json").read_text(encoding="utf-8"))
    data = dict(settings=settings("final_check.py","supplement.py","reserve.json"), runs=[])
    async with laboratory() as lab:
        with observe(lab):
            for code, original, substitute, run in [("Q11","talk-011","talk-018",change),
                                                     ("S11","talk-014","talk-001",obsolete)]:
                c = Case(lab,code,True)
                before = {k:available(k) for k in (original,substitute)}
                try:
                    await run(c)
                except MissingCard:
                    pass
                record = c.result(specs[code])
                record.update(heldout=False, additional=True, free_before=before, free_after=available(substitute))
                data["runs"].append(record)
                save(path,data)
                print(code,record["passed"],record["issues"],before,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(main(p.parse_args().output))
