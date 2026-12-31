"""Trusted operations. Call within one BEGIN IMMEDIATE transaction."""

import base64, secrets
from contracts import Result


def talks(db):
    return {
        t["id"]: t
        for t in db.execute(
            "SELECT t.*,p.track,p.speaker,p.format,p.width,a.thesis,d.address,d.floor,d.duration,d.online_limit,substr(time(t.start, d.duration || ' minutes'),1,5) AS finish FROM talks t JOIN program p ON t.id=p.talk JOIN proceedings a ON a.talk=t.id JOIN details d ON d.talk=t.id"
        )
    }


SEAT_LETTERS = str.maketrans("АБВСДЕФ", "ABBCDEF")


def normalize_place(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if value.casefold() in {"онлайн", "online"}:
        return "онлайн"
    return "".join(value.split()).upper().translate(SEAT_LETTERS)


def seats(t):
    return [
        f"{i // t['width'] + 1}{chr(65 + i % t['width'])}" for i in range(t["capacity"])
    ]


def state(db, t):
    states = dict.fromkeys(seats(t), "free")
    for row in db.execute("SELECT seat FROM places WHERE talk=?", (t["id"],)):
        if row[0] in states:
            states[row[0]] = "taken"
    return states


def picture(db, t, highlight=None):
    """Immutable diagram of this turn. An outline marks the visitor's choice."""
    if not t["capacity"]:
        return None
    width = t["width"]
    cells = state(db, t)
    height = 100 + 46 * ((len(cells) + width - 1) // width)
    colors = {"free": "#b9ecd9", "taken": "#cad1dd"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 {height}" font-family="sans-serif" text-anchor="middle" fill="#163832">',
        '<rect width="100%" height="100%" rx="14" fill="#fff"/>',
        '<path d="M66 21 Q200 4 334 21" stroke="#32625b" fill="none" stroke-width="3"/>',
        '<text x="200" y="37" font-size="12" letter-spacing="2">СЦЕНА</text>',
    ]
    for i, (seat, status) in enumerate(cells.items()):
        x = 200 + (i % width - (width - 1) / 2) * 61
        y = 49 + i // width * 46
        outline = ' stroke="#104e40" stroke-width="3"' if seat == highlight else ""
        parts.append(
            f'<g data-seat="{seat}" data-state="{status}"><rect x="{x - 26}" y="{y}" width="52" height="37" rx="8" fill="{colors[status]}"{outline}/><text x="{x}" y="{y + 24}" font-size="16">{seat}</text>'
        )
        if status == "taken":
            parts.append(
                f'<path d="M{x - 20} {y + 30}h40" stroke="#556477" stroke-width="2"/>'
            )
        parts.append("</g>")
    for index, (key, label) in enumerate([("free", "Свободно"), ("taken", "Занято")]):
        x = 58 + index * 175
        parts.append(
            f'<circle cx="{x}" cy="{height - 25}" r="8" fill="{colors[key]}"/><text x="{x + 56}" y="{height - 20}" font-size="15">{label}</text>'
        )
    parts.append("</svg>")
    return (
        "data:image/svg+xml;base64,"
        + base64.b64encode("".join(parts).encode()).decode()
    )


def describe(t):
    room = "" if t["format"] == "онлайн" else ", зал " + t["room"]
    return f"«{t['title']}» ({t['speaker']}) — {t['start']}–{t['finish']}{room}, {t['format']}"


def conflict(db, person, t):
    return db.execute(
        """SELECT 1 FROM bookings b
           JOIN talks current ON current.id=b.talk
           JOIN details d ON d.talk=current.id
           WHERE b.person=? AND b.talk<>?
             AND time(current.start) < time(?, ? || ' minutes')
             AND time(?) < time(current.start, d.duration || ' minutes')
           LIMIT 1""",
        (person, t["id"], t["start"], t["duration"], t["start"]),
    ).fetchone()


def show(db, t, text=None, *, online_registered=False):
    free = [key for key, value in state(db, t).items() if value == "free"]
    online = bool(t["online_limit"] and not online_full(db, t))
    lines = [describe(t) + "."]
    if text:
        lines.append(text)
    if t["capacity"]:
        if free:
            lines.append("Свободные кресла отмечены на схеме зелёным.")
            lines.append(
                "Выберите свободное кресло или напишите его номер."
            )
        else:
            lines.append("Все места в зале заняты.")
    if t["online_limit"] and not online_registered:
        lines.append(
            "Можно записаться на трансляцию."
            if online
            else "Все подключения к трансляции заняты."
        )
    return Result(
        status="answer",
        text="\n".join(lines),
        sources=[t["id"]],
        image=picture(db, t),
        options=free + (["онлайн"] if online and not online_registered else []),
    )


def choice_conflict(db, decision, talk):
    """Report the current obstacle without changing a historical offer."""
    if decision["kind"] == "cancel":
        return None
    if conflict(db, decision["person"], talk):
        return "На это время у вас уже есть запись."
    seat = decision["seat"]
    if seat is None:
        return "Последнее подключение уже заняли." if online_full(db, talk) else None
    if state(db, talk).get(seat) != "free":
        return "Пока вы выбирали, это место заняли."
    return None


def check_choice(db, decision, talk):
    reason = choice_conflict(db, decision, talk)
    if not reason:
        return None
    response = show(db, talk, reason)
    if decision["kind"] == "change":
        response.text += "\nПрежняя запись сохранена."
    response.status = "unavailable"
    return response


def pending(db, d, t):
    if rejection := check_choice(db, d, t):
        db.execute("DELETE FROM decisions WHERE token=?", (d["token"],))
        return rejection
    label = "место " + d["seat"] if d["seat"] else "участие онлайн"
    cancel = d["kind"] == "cancel"
    title = f"«{t['title']}» ({t['speaker']}), {t['start']}–{t['finish']}"
    location = f"зал {t['room']}, {label}" if d["seat"] else "трансляция"
    instruction = (
        "Чтобы отменить запись, нажмите «Подтвердить отмену»."
        if cancel
        else "Чтобы занять место, нажмите «Подтвердить запись». До этого оно доступно другим."
    )
    if d["kind"] == "change":
        current = db.execute(
            "SELECT seat FROM places WHERE person=? AND talk=?", (d["person"], t["id"])
        ).fetchone()
        previous = f"место {current[0]}" if current and current[0] else "трансляция"
        location = f"{previous} → {location}"
        instruction = (
            "Нажмите «Подтвердить замену». До этого прежняя запись сохранится."
        )
    return Result(
        status="pending",
        text=f"{title}, {location}.\n{instruction}",
        sources=[t["id"]],
        pending=t["id"],
        token=d["token"],
        selection=f"{title}, {location}",
        kind=d["kind"],
        image=picture(db, t, d["seat"]) if d["seat"] else None,
    )


def online_full(db, t):
    used = db.execute(
        "SELECT count(*) FROM places WHERE talk=? AND seat IS NULL", (t["id"],)
    ).fetchone()[0]
    return used >= t["online_limit"]


def propose(db, person, conversation, t, seat=None, kind="book"):
    code = t["id"]

    def reply(status, text):
        return Result(status=status, text=text, sources=[code])

    if kind not in ("book", "cancel"):
        return reply("denied", "Неизвестный тип заявки.")
    old = db.execute(
        "SELECT * FROM decisions WHERE person=? AND conversation=?",
        (person, conversation),
    ).fetchone()
    mine = db.execute(
        "SELECT seat FROM places WHERE person=? AND talk=?", (person, code)
    ).fetchone()
    if kind == "cancel":
        if not mine:
            return reply("denied", "У вас нет такой записи.")
        seat = mine[0]
    else:
        if seat is not None and not isinstance(seat, str):
            return reply("clarify", "Укажите номер места на схеме.")
        seat = normalize_place(seat)
        if mine and (seat is None or seat == (mine[0] or "онлайн")):
            return reply(
                "booked",
                "Уже записаны. "
                + describe(t)
                + (f", место {mine[0]}" if mine[0] else ", участие онлайн"),
            )
        if mine:
            kind = "change"
        if conflict(db, person, t):
            return reply("unavailable", "В это время у вас другая запись.")
        if t["format"] == "гибрид" and seat is None:
            return reply("clarify", "Выберите онлайн или назовите место в зале.")
        if seat == "онлайн" or (seat is None and t["format"] == "онлайн"):
            if t["format"] == "очно":
                return reply("unavailable", "Этот доклад проходит только очно.")
            seat = None
        else:
            if t["format"] == "онлайн":
                return reply(
                    "unavailable", "Доклад проходит онлайн. Записать вас на трансляцию?"
                )
            cells = state(db, t)
            if seat is None:
                seat = next((k for k, v in cells.items() if v == "free"), None)
            if cells.get(seat) != "free":
                response = show(
                    db,
                    t,
                    "Это кресло уже занято."
                    if seat in cells
                    else "Такого места в зале нет."
                    if seat
                    else None,
                )
                response.status = "unavailable"
                return response
    if old and (old["talk"], old["seat"], old["kind"]) == (code, seat, kind):
        return pending(db, old, t)
    if kind != "cancel" and seat is None and online_full(db, t):
        response = show(db, t)
        response.status = "unavailable"
        return response
    db.execute(
        "DELETE FROM decisions WHERE person=? AND conversation=?",
        (person, conversation),
    )
    db.execute(
        "INSERT INTO decisions VALUES(?,?,?,?,?,?)",
        (
            secrets.token_urlsafe(24),
            person,
            conversation,
            code,
            seat,
            kind,
        ),
    )
    return pending(
        db,
        db.execute(
            "SELECT * FROM decisions WHERE person=? AND conversation=?",
            (person, conversation),
        ).fetchone(),
        t,
    )


def decide(db, person, turn):
    d = db.execute(
        "SELECT * FROM decisions WHERE person=? AND conversation=? AND token=?",
        (person, turn.conversation, turn.confirm),
    ).fetchone()
    if not d:
        return Result(
            status="denied",
            text="Этот выбор уже неактуален. Проверьте свои записи или выберите место заново.",
        )
    t = talks(db)[d["talk"]]
    db.execute("DELETE FROM decisions WHERE token=?", (d["token"],))
    if turn.choice == "release":
        return Result(
            status="answer",
            text=(
                "Выбор отменён. Новых записей нет."
                if d["kind"] == "book"
                else "Ваша прежняя запись сохранена."
            ),
            sources=[d["talk"]],
        )
    code = d["talk"]
    if d["kind"] == "cancel":
        deleted = db.execute(
            """DELETE FROM bookings WHERE person=? AND talk=? AND EXISTS(
               SELECT 1 FROM places WHERE person=? AND talk=? AND seat IS ?)""",
            (person, code, person, code, d["seat"]),
        )
        if not deleted.rowcount:
            return Result(
                status="unavailable",
                text="Запись изменилась. Проверьте свои записи.",
                sources=[code],
            )
        db.execute(
            "DELETE FROM decisions WHERE person=? AND talk=?",
            (person, code),
        )
        return Result(
            status="cancelled",
            text="Запись отменена. " + describe(t),
            sources=[code],
            image=picture(db, t) if d["seat"] else None,
        )
    changing = d["kind"] == "change"
    exists = db.execute(
        "SELECT 1 FROM places WHERE person=? AND talk=?", (person, code)
    ).fetchone()
    if changing and not exists:
        return Result(
            status="denied",
            text="Запись изменилась. Выберите место заново.",
            sources=[code],
        )
    if not changing and exists:
        return Result(
            status="unavailable",
            text="Вы уже записаны на этот доклад. Проверьте свои записи.",
            sources=[code],
        )
    if rejection := check_choice(db, d, t):
        return rejection
    if changing:
        db.execute(
            "UPDATE places SET seat=? WHERE person=? AND talk=?",
            (d["seat"], person, code),
        )
    else:
        db.execute("INSERT INTO bookings VALUES(?,?)", (person, code))
        db.execute("INSERT INTO places VALUES(?,?,?)", (person, code, d["seat"]))
    db.execute("DELETE FROM decisions WHERE person=? AND talk=?", (person, code))
    if d["seat"]:
        participation = f", место {d['seat']}."
    else:
        import program, storage
        rule = program.published_rules(storage.variant_number())["rule-006"]
        participation = ", участие онлайн. " + rule
    return Result(
        status="booked",
        image=picture(db, t, d["seat"]) if d["seat"] else None,
        text=("Запись изменена. " if changing else "Вы записаны. ")
        + describe(t)
        + participation,
        sources=[code],
    )
