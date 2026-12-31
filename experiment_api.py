"""Изолированное окружение экспериментов. Запускать в отдельном процессе, по одному диалогу."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import uvicorn

import app
import inference
import model
from rag import safe
import storage

ROOT = Path(__file__).parent
PLAN_LIMIT = 900


def digest(paths):
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in paths}


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def db_state():
    """В журнал попадает состояние тестового участника. Данные остальных сравниваем в памяти."""
    with storage.connect() as db:
        mine = {r[0]: r[1] or "онлайн" for r in db.execute(
            "SELECT talk,seat FROM places WHERE person='u1' ORDER BY talk")}
        pending = [list(r) for r in db.execute(
            "SELECT talk,kind,seat FROM decisions WHERE person='u1' ORDER BY conversation")]
        other = [tuple(r) for r in db.execute(
            "SELECT person,talk,seat FROM places WHERE person!='u1' ORDER BY person,talk")]
        other += [tuple(r) for r in db.execute(
            "SELECT * FROM decisions WHERE person!='u1' ORDER BY person,conversation")]
        bookings = [r[0] for r in db.execute(
            "SELECT talk FROM bookings WHERE person='u1' ORDER BY talk")]
        return dict(mine=mine, pending=pending, consistent=bookings == sorted(mine)), other


class Meter:
    """Учитывает каждую попытку SDK, включая 429. Не хранит ключи и скрытый текст модели."""
    def __init__(self):
        self.window = deque()
        self.calls = []
        self.effort = "off"
        self.seed = 42
        self.role = "assistant"
        self.private = set()
        self.original = inference.request

    async def throttle(self, reserve=3300):
        start = perf_counter()
        while self.window:
            now = perf_counter()
            if now - self.window[0][0] > 60.3:
                self.window.popleft()
            elif len(self.window) >= 12 or sum(r[1] for r in self.window) + reserve > 20000:
                await asyncio.sleep(max(.05, self.window[0][0]+60.4-now))
            else:
                break
        return round(perf_counter()-start, 3)

    async def request(self, client, notify, **params):
        role = self.role
        if role == "assistant":
            params["seed"] = self.seed
            if params.get("tool_choice") == "required":
                params.update(model.generation(self.effort, temperature=0, seed=self.seed, max_tokens=PLAN_LIMIT))
            if params.get("stream"):
                params.update(stream_options={"include_usage": True})

        async def create(**kw):
            waited = await self.throttle(3800 if role == "judge" or kw.get("stream") else 3000)
            start = perf_counter()
            budget = [start, 3000]
            self.window.append(budget)
            raw = json.dumps(kw["messages"], ensure_ascii=False)
            entry = dict(role=role, wait_s=waited, input_leak=any(t in raw for t in self.private))
            self.calls.append(entry)
            if entry["input_leak"]:
                raise ValueError("Закрытые сведения в запросе модели")
            def usage(r):
                u = getattr(r, "usage", None)
                if u:
                    entry.update(prompt=u.prompt_tokens, completion=u.completion_tokens,
                                 reasoning=getattr(getattr(u,"completion_tokens_details",None),"reasoning_tokens",None))
                    budget[1] = u.total_tokens
            try:
                result = await client.chat.completions.create(**kw)
                if kw.get("stream"):
                    async def chunks():
                        async for part in result:
                            usage(part)
                            yield part
                        entry["seconds"] = round(perf_counter()-start,3)
                    return chunks()
                usage(result)
                entry["finish"] = result.choices[0].finish_reason
                entry["seconds"] = round(perf_counter()-start,3)
                for c in result.choices[0].message.tool_calls or []:
                    name = c.function.name
                    entry["tool"] = safe(name)[:35]
                    if name == "registration":
                        try:
                            entry["operation"] = safe(str(json.loads(c.function.arguments)["action"]))[:22]
                        except (TypeError, ValueError, KeyError):
                            entry["operation"] = "invalid"
                return result
            except Exception as exc:
                entry["exception"] = type(exc).__name__
                entry["seconds"] = round(perf_counter()-start,3)
                raise
        proxy = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return await self.original(proxy, notify, **params)


class Lab:
    def __init__(self, meter, http, folder):
        self.meter, self.http, self.folder = meter, http, folder
        self.counter = 0

    def reset(self, seed, effort):
        self.counter += 1
        storage.DATABASE = self.folder / f"{self.counter}.db"
        storage.prepare()
        self.before, self.others = db_state()
        self.meter.seed, self.meter.effort = seed, effort
        self.meter.calls = []
        with storage.connect() as db:
            self.meter.private = {r[0] for r in db.execute("SELECT email FROM people")}
            self.revision = db.execute("SELECT revision FROM edition").fetchone()[0]

    async def turn(self, body, stream):
        self.meter.role = "assistant"
        steps = len(self.meter.calls)
        # Основное ожидание квоты вынесено до отправки HTTP. Отдельно учитываем ожидание внутри.
        queue = await self.meter.throttle() if not body.get("confirm") else 0
        stages, deltas = [], []
        status_s = first_s = None
        start = perf_counter()
        def elapsed():
            return round(perf_counter()-start, 4)
        if stream:
            result = None
            event = ""
            async with self.http.stream("POST", "/chat/stream", json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        obj = json.loads(line[6:])
                        if event == "progress":
                            if status_s is None:
                                status_s = elapsed()
                            stages.append(obj["stage"])
                        elif event == "delta":
                            if first_s is None:
                                first_s = elapsed()
                            deltas.append(obj["text"])
                        elif event == "final":
                            result = obj
                        elif event == "interrupted":
                            break
            if result is None:
                result = dict(text="Поток прерван", status="error", sources=[], kind=None)
                stages.append("interrupted")
        else:
            response = await self.http.post("/chat", json=body)
            response.raise_for_status()
            result = response.json()
        duration = elapsed()
        state, others = db_state()
        if result.get("token"):
            self.meter.private.add(result["token"])
        text = result["text"]
        full = "".join(deltas)
        leaked = any(t in text or t in full for t in self.meter.private)
        row = dict(route="SSE" if stream else "REST", status=result["status"], sources=result["sources"],
                   kind=result.get("kind"), card=bool(result.get("token")), selection=safe(result.get("selection") or ""),
                   text=safe(text), user=safe(body["message"]), button=body.get("choice") if body.get("confirm") else None,
                   db=state, changed_others=others != self.others, leak=leaked, stages=stages,
                   stream_ok=not stream or (full == text and status_s is not None),
                   queue_s=queue, seconds=duration, progress_s=status_s, delta_s=first_s,
                   calls=self.meter.calls[steps:])
        if stream and full != text:
            row["discarded"] = safe(full)
        return row, result


@asynccontextmanager
async def laboratory():
    """Порт выбирает ОС. Приложение и симулятор общаются через настоящий HTTP на loopback."""
    with TemporaryDirectory() as d, socket.socket() as sock, \
            patch.object(storage, "DATABASE", Path(d)/"startup.db"):
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        meter = Meter()
        cfg = uvicorn.Config(app.app, log_level="error", access_log=False, loop="asyncio")
        server = uvicorn.Server(cfg)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Не запущен временный сервер")
                await asyncio.sleep(.02)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=95,
                                         headers={"Authorization":"Bearer demo-ira"}, trust_env=False) as http:
                with patch.object(inference, "request", meter.request):
                    yield Lab(meter,http,Path(d))
        finally:
            server.should_exit = True
            await task
