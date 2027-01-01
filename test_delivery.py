"""Два независимых запроса в одном event loop и переключение между наборами данных."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app
from check_rag import read_response
from fake_model import scripted_client
import inference
import model
import storage
import venue

AUTH={"Authorization":"Bearer demo-ira"}


@pytest.mark.parametrize("slow_stream",[False,True])
def test_waiting_for_qwen_does_not_block_other_route(tmp_path,monkeypatch,slow_stream):
    monkeypatch.setattr(storage,"DATABASE",tmp_path/"test.db")
    storage.prepare()
    ask=inference.request
    monkeypatch.setattr(model,"make_client",lambda:scripted_client(("registration",dict(action="mine")), "SELF")[0])

    async def run():
        waiting,release=asyncio.Event(),asyncio.Event()

        async def hold_one(client,notify,**kwargs):
            if "Длинный запрос" in kwargs["messages"][-1]["content"]:
                waiting.set()
                await asyncio.wait_for(release.wait(),10)
            return await ask(client,notify,**kwargs)

        monkeypatch.setattr(inference,"request",hold_one)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app),base_url="http://test",
                                     headers=AUTH) as http:
            async def visit(stream,chat,text):
                body=dict(conversation=chat,request_id=chat,message=text)
                response=await http.post("/chat/stream" if stream else "/chat",json=body)
                answer,events=read_response(response,stream)
                assert answer["status"]=="answer" and not answer["sources"]
                if stream:
                    assert events[0]=="accepted" and "model" in events and "save" in events

            task=asyncio.create_task(visit(slow_stream,"first","Длинный запрос о моих записях"))
            try:
                await asyncio.wait_for(waiting.wait(),3)
                await asyncio.wait_for(visit(not slow_stream,"second","Мои записи"),3)
                assert not task.done()
                with storage.connect() as db:
                    assert [r[0] for r in db.execute("SELECT conversation FROM turns")]==["second"]
            finally:
                release.set()
                await task
    asyncio.run(run())


def test_dataset_switch_and_return(tmp_path,monkeypatch):
    def visit(variant):
        monkeypatch.setenv("CONFERENCE_SEED",str(variant))
        monkeypatch.setattr(storage,"DATABASE",tmp_path/f"{variant}.db")
        folder=Path(__file__).parent/"data"
        if variant==217:
            folder=folder/"control"
        rules=json.loads((folder/"rules.json").read_text())
        talks=json.loads((folder/"talks.json").read_text())
        with TestClient(app.app) as client:
            response=client.post("/search",json=dict(query="Когда кофе в фойе?",method="hybrid",k=5),headers=AUTH)
            assert "rule-005" in response.raise_for_status().json()["ids"]
            with storage.connect() as db:
                assert dict(db.execute("SELECT id,body FROM documents"))==rules
                for talk in talks:
                    occupied=db.execute("SELECT seat FROM places WHERE talk=? AND person LIKE 'guest-%'",
                                        (talk["id"],)).fetchall()
                    assert sorted(r[0] for r in occupied if r[0])==sorted(talk.get("initial_seats",[]))
                    assert sum(r[0] is None for r in occupied)==talk.get("initial_online",0)
                if variant==12:
                    row=db.execute("SELECT seat FROM places WHERE person='u1'").fetchone()
                    if not row:
                        t=venue.talks(db)["talk-010"]
                        pending=venue.propose(db,"u1","demo",t,"2A")
                        from contracts import Turn
                        turn=Turn(conversation="demo",message="Да",request_id="button",confirm=pending.token)
                        assert venue.decide(db,"u1",turn).status=="booked"
                    else:
                        assert row[0]=="2A"
                else:
                    assert not db.execute("SELECT * FROM places WHERE person='u1'").fetchall()
            return rules["rule-005"]
    personal=visit(12)
    assert visit(217)!=personal
    assert visit(12)==personal
    with storage.connect() as db:
        assert db.execute("SELECT seat FROM places WHERE person='u1'").fetchone()[0]=="2A"
