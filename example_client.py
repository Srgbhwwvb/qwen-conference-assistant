"""Client for the local conference API. No model key is needed here."""
import json
from time import perf_counter
from uuid import uuid4

import httpx


def ask(client, conversation, message, *, stream=False):
    body = dict(conversation=conversation, request_id=uuid4().hex, message=message)
    if not stream:
        return client.post("/chat", json=body).raise_for_status().json()

    start = perf_counter()
    chunks = []
    event = None
    with client.stream("POST", "/chat/stream", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "progress":
                    print(f"{perf_counter() - start:.2f} с", data["stage"])
                elif event == "delta":
                    chunks.append(data["text"])
                    print(f"{perf_counter() - start:.2f} с", "delta", repr(data["text"]), flush=True)
                elif event == "interrupted":
                    raise RuntimeError("Сервер отменил черновик ответа. Отбросьте полученные фрагменты.")
                elif event == "final":
                    if "".join(chunks) != data["text"]:
                        raise RuntimeError("Фрагменты не совпадают с итоговым ответом.")
                    print(f"{perf_counter() - start:.2f} с", "final")
                    return data
    raise RuntimeError("Поток закрылся до получения final")


if __name__ == "__main__":
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": "Bearer demo-sim0"},
        timeout=100,
    ) as client:
        conversation = uuid4().hex
        print(ask(client, conversation, "Где получить бейдж?")["text"])
        print(ask(client, conversation, "А когда?", stream=True)["text"])
        print(client.get("/me/registrations").raise_for_status().json())
