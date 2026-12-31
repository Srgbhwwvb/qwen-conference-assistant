"""Повтор всех рекомендаций с явно заданным форматом на одном снимке кода."""
import argparse
import asyncio
from pathlib import Path
from unittest.mock import patch

from experiment_api import laboratory, save
from review_suite import FILES, Reviewed, design, extra, new_case, open_case, preflight
from trial import clean_output, observe, settings
import rag

CODES=("Q2","Q9","R1","R2","R3","R4")


async def run(path):
    clean_output(path)
    preflight()
    data=dict(settings=settings(*FILES,"focus_check.py"),runs=[])
    lookup=rag.find
    async with laboratory() as lab:
        with observe(lab):
            for code,stream,spec in design():
                if code not in CODES:
                    continue
                shown=[]
                def trace(*args,**kw):
                    docs=lookup(*args,**kw)
                    shown.extend(d["id"] for d in docs)
                    return docs
                c=Reviewed(lab,code,stream,spec)
                with patch.object(rag,"find",trace):
                    await (extra if code.startswith("R") else new_case if code=="Q9" else open_case)(c)
                row=c.result(spec)
                row["candidates"]=shown
                data["runs"].append(row)
                save(path,data)
                print(code,row["passed"],shown,row["issues"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(run(p.parse_args().output))
