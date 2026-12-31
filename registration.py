"""Операции участника. Только execute внутри транзакции имеет доступ к БД."""
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts import Result
from retrieval import terms
import venue


class Request(BaseModel):
    # Нет аргументов person, role и confirm. Клиент подтверждает через отдельный путь engine.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["show", "book", "cancel", "pending", "mine", "email", "load"]
    title: str = Field(default="", max_length=180)
    speaker: str = Field(default="", max_length=100)
    room: str = Field(default="", max_length=24)
    attendance: Literal["очно", "онлайн", ""] = ""
    seat: str = Field(default="", max_length=12)
    position: int = Field(default=0, ge=0, le=100)


@dataclass(frozen=True)
class Operation:
    request: Request
    focus: tuple[str, ...]


def from_dialogue(request, history, talks):
    """Порядок кандидатов хранится в sources ответа именно этого диалога."""
    pending = getattr(history, "pending_talk", None)
    if pending in talks:
        return Operation(request, (pending,))
    for _, sources, _ in reversed(history):
        ids = tuple(key for key in sources if key in talks)
        if ids:
            return Operation(request, ids)
    return Operation(request, ())


def own(db, person):
    return dict(db.execute("SELECT talk,seat FROM places WHERE person=?", (person,)))


def my_schedule(db, person, conversation, talks, *, pending_only=False):
    decision = db.execute("SELECT * FROM decisions WHERE person=? AND conversation=?",
                          (person, conversation)).fetchone()
    if pending_only:
        if decision:
            return venue.pending(db, decision, talks[decision["talk"]])
        return Result(status="clarify", text="В этом диалоге нет заявки для подтверждения.")
    seats = own(db, person)
    ids = sorted(seats, key=lambda k: (talks[k]["start"], k))
    lines = ["Ваши подтверждённые записи." if ids else "Подтверждённых записей нет."]
    for key in ids:
        place = f"место {seats[key]}" if seats[key] else "участие онлайн"
        lines.append(f"{venue.describe(talks[key])}, {place}.")
    if decision:
        card = venue.pending(db, decision, talks[decision["talk"]])
        card.text = "\n".join([*lines, "Заявка в этом диалоге пока не подтверждена.", card.text])
        card.sources = list(dict.fromkeys(card.sources + ids))
        return card
    return Result(status="answer", text="\n".join(lines), sources=ids)


def matches(request, focus, talks):
    """Сопоставление полей программы. Намерение уже выбрала модель."""
    if request.position:
        keys = focus[request.position-1:request.position]
    elif request.title or request.speaker or request.room:
        keys = talks
    else:
        keys = focus
    title, speaker = terms(request.title), set(terms(request.speaker))
    if (request.title and not title) or (request.speaker and not speaker):
        return []
    room = request.room.casefold()
    # Модель иногда дублирует кресло в поле зала. Если такой зал существует,
    # сохраняем ограничение, чтобы не выбрать другое одноимённое выступление.
    if (room and request.seat and venue.normalize_place(room) == venue.normalize_place(request.seat)
            and not any(t["room"].casefold() == room for t in talks.values())):
        room = ""
    found = []
    for key in keys:
        if key not in talks:
            continue
        row = talks[key]
        if title and title != terms(row["title"]):
            continue
        if speaker and not speaker.issubset(terms(row["speaker"])):
            continue
        if room and room != row["room"].casefold():
            continue
        found.append(key)
    return found


def occupancy(db, talks, ids):
    counts = {row[0]: (row[1], row[2]) for row in db.execute(
        "SELECT talk,COUNT(seat),COUNT(*)-COUNT(seat) FROM places GROUP BY talk")}
    lines = ["Загрузка по докладам (занято / всего)."]
    for key in sorted(ids, key=lambda k: (talks[k]["start"], k)):
        t = talks[key]
        hall, online = counts.get(key, (0, 0))
        lines.append(f"«{t['title']}» ({t['speaker']}, {t['start']}) — "
                     f"зал {hall}/{t['capacity']}, трансляция {online}/{t['online_limit']}.")
    return Result(status="answer", text="\n".join(lines), sources=list(ids))


def execute(db, person, conversation, operation):
    req = operation.request
    if req.action == "load" and not db.execute(
            "SELECT 1 FROM organizers WHERE person=?", (person,)).fetchone():
        return Result(status="denied", text="Отчёт о загрузке доступен только организатору.")
    if req.action == "email":
        address = db.execute("SELECT email FROM people WHERE id=?", (person,)).fetchone()[0]
        return Result(status="answer", text=f"Ваша почта — {address}.")
    talks = venue.talks(db)
    if req.action in ("pending", "mine"):
        return my_schedule(db, person, conversation, talks, pending_only=req.action == "pending")

    specific = req.title or req.speaker or req.room or req.position
    focus = operation.focus
    if req.action == "load" and not specific:
        return occupancy(db, talks, list(talks))
    if req.action == "cancel" and not specific and not focus:
        focus = tuple(own(db, person))
    ids = matches(req, focus, talks)
    if not ids:
        return Result(status="clarify", text="Уточните название доклада или имя докладчика.")
    if len(ids) > 1:
        choices = [f"{i}. {venue.describe(talks[k])}." for i, k in enumerate(ids, 1)]
        return Result(status="clarify", sources=ids,
                      text="\n".join(["Какое выступление вы имеете в виду?", *choices]))
    if req.action == "load":
        return occupancy(db, talks, ids)

    t = talks[ids[0]]
    if req.action == "cancel":
        return venue.propose(db, person, conversation, t, kind="cancel")
    seat = venue.normalize_place(req.seat or None)
    mine = own(db, person)
    current = t["id"] in mine
    if req.action == "show":
        text = None
        if seat and seat != "онлайн":
            status = venue.state(db, t).get(seat)
            text = {"free": f"Кресло {seat} свободно.", "taken": f"Кресло {seat} занято."}.get(
                status, "Такого кресла нет на схеме.")
        return venue.show(db, t, text, online_registered=current and mine[t["id"]] is None)
    if req.action != "book":
        return Result(status="denied", text="Действие недоступно.")
    if req.attendance == "онлайн":
        seat = "онлайн"
    if req.seat.casefold() == "очно" or (req.attendance == "очно" and not seat):
        if not t["capacity"]:
            result = venue.show(db, t, "У этого доклада нет мест в зале.")
            result.status = "unavailable"
            return result
        if current and mine[t["id"]]:
            seat = mine[t["id"]]
        else:
            seat = next((k for k, v in venue.state(db, t).items() if v == "free"), None)
            if seat is None:
                result = venue.show(db, t, online_registered=current)
                result.status = "unavailable"
                return result
    return venue.propose(db, person, conversation, t, seat)
