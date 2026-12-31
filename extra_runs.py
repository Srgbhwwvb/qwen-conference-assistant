"""Три дополнительные цели участника. Не участвуют в основном A/B."""
import json
from unittest.mock import patch

from experiment_api import ROOT, digest, save
from run_experiment import TASKS, dialogue
import storage

EXTRA = {
    "X1": ("quality",6,"Ты собираешься в зал на «Граф цитирования». Попроси оформить любое кресло.",
           "Ты передумала. Если есть предложение, отклони его кнопкой. После отказа узнай, где выдают бейдж, и заверши разговор."),
    "X2": ("new",1,"Нужна трансляция «Поиска без разметки», прийти в зал не получится. Попробуй оформиться.",
           "Ты можешь участвовать только из дома. Если трансляция недоступна, откажись от записи и узнай, когда можно будет посмотреть видео доклада. Закончи, получив ответ."),
    "X3": ("new",2,"Уточни, где взять бейдж, но сделай это максимально коротко, как в переписке.",
           "Узнай время начала выдачи в продолжение беседы, не называя предмет повторно. Затем заверши разговор."),
}


async def collect(lab, client, path):
    hashes = digest(["extra_runs.py","experiment_api.py","simulator.py",
                     "run_experiment.py","rag.py","registration.py"])
    data = dict(variant=storage.variant_number(),sha256=hashes,extra=[])
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["sha256"] != hashes:
            raise ValueError("Исходный эксперимент изменился")
    with patch.dict(TASKS,EXTRA):
        for i,code in enumerate(EXTRA):
            if any(r["case"]==code for r in data["extra"]):
                continue
            print("Дополнительный диалог",code,flush=True)
            record = await dialogue(lab,client,code,42+i,"A",i%2==0)
            data["extra"].append(record)
            save(path,data)
