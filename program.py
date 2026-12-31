import json, hashlib
from pathlib import Path
from functools import lru_cache
from types import MappingProxyType


def dataset(variant):
    root = Path(__file__).with_name("data")
    assignment = root / "variant.json"
    if not (root / "talks.json").is_file():
        raise FileNotFoundError(
            "Скачайте архив данных на https://45.12.6.139/ и распакуйте в папку с app.py. "
            "Проверьте, что файл data/talks.json лежит рядом с data/variant.json."
        )
    if assignment.exists():
        assigned = json.loads(assignment.read_text(encoding="utf8"))
        if variant == 217:
            root = root / "control"
        elif variant != assigned:
            raise ValueError(f"This edition contains variants {assigned} and 217")
    talks, rooms, theses, rules = [
        json.loads((root / f"{name}.json").read_text(encoding="utf8"))
        for name in ("talks", "rooms", "theses", "rules")
    ]
    if len({t["id"] for t in talks}) != len(talks) or {t["id"] for t in talks} != set(
        theses
    ):
        raise ValueError("Each talk needs a unique ID and one thesis")
    validate_schedule(talks, rooms)
    return talks, rooms, theses, rules


@lru_cache(maxsize=32)
def published_rules(variant):
    return MappingProxyType(dataset(variant)[3])


def seed_occupancy(db, talks):
    from venue import seats
    for code, talk in talks.items():
        occupied = talk.get("initial_seats", [])
        online = talk.get("initial_online", 0)
        if not 0 <= online <= talk["online_limit"] or len(set(occupied)) != len(occupied):
            raise ValueError(f"Invalid initial occupancy for {code}")
        if occupied:
            room = db.execute("SELECT capacity,width FROM talks JOIN program ON id=talk WHERE id=?", (code,)).fetchone()
            if not set(occupied) <= set(seats(room)):
                raise ValueError(f"Unknown seat for {code}")
        for n, seat in enumerate([*occupied, *([None] * online)]):
            person = f"guest-{code}-{n}"
            db.execute("INSERT INTO people VALUES(?,?)", (person, person+"@example.test"))
            db.execute("INSERT INTO bookings VALUES(?,?)", (person, code))
            db.execute("INSERT INTO places VALUES(?,?,?)", (person, code, seat))


def validate_schedule(talks, rooms):
    from datetime import datetime

    usage = {}
    for talk in talks:
        start = datetime.strptime(talk["start"], "%H:%M")
        minutes = start.hour * 60 + start.minute
        finish = minutes + talk["duration"]
        if not minutes < finish < 1440 or start.strftime("%H:%M") != talk["start"]:
            raise ValueError(f"Bad time for {talk['id']}")
        room = talk["room"]
        mode = talk["format"]
        if mode not in ("очно", "гибрид", "онлайн") or (talk["online_limit"] > 0) != (
            mode != "очно"
        ):
            raise ValueError(f"Invalid format for {talk['id']}")
        keys = [talk["speaker"]]
        if mode != "онлайн":
            settings = rooms[room]
            if not 1 <= settings["width"] <= 6 or settings["capacity"] < 1:
                raise ValueError(f"Invalid seating plan {room}")
            keys.append(room)
        elif room != "—":
            raise ValueError("Online presentations have no room")
        for key in keys:
            prior = usage.setdefault(key, [])
            if any(minutes < b and a < finish for a, b in prior):
                raise ValueError(f"Schedule conflict for {key}")
            prior.append((minutes, finish))


def seed(db, variant=217):

    db.executescript("""
    CREATE TABLE IF NOT EXISTS program(talk PRIMARY KEY, track, speaker, format, width INTEGER);
    CREATE TABLE IF NOT EXISTS places(person,talk,seat,PRIMARY KEY(person,talk),UNIQUE(talk,seat),
      FOREIGN KEY(person,talk) REFERENCES bookings(person,talk) ON DELETE CASCADE);

    """)

    db.execute("BEGIN IMMEDIATE")
    if any(row[1] == "expires" for row in db.execute("PRAGMA table_info(decisions)")):
        # Legacy holds are not valid consent under the new rules.
        for trigger in (
            "invalidate_schedule",
            "invalidate_format",
            "invalidate_duration",
        ):
            db.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        db.execute("ALTER TABLE decisions RENAME TO legacy_holds")
    db.execute("""CREATE TABLE IF NOT EXISTS decisions(
        token TEXT PRIMARY KEY,person,conversation,talk,seat,kind,UNIQUE(person,conversation))""")
    db.commit()
    db.execute("CREATE TABLE IF NOT EXISTS proceedings(talk PRIMARY KEY, thesis TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS details(talk PRIMARY KEY, address, floor, duration, online_limit)"
    )
    db.execute("CREATE TABLE IF NOT EXISTS edition(variant INTEGER, revision TEXT)")
    db.executescript("""
    CREATE INDEX IF NOT EXISTS idx_turns_dialog ON turns(person, conversation);

    CREATE TRIGGER IF NOT EXISTS invalidate_schedule AFTER UPDATE OF start,room,title ON talks
    WHEN OLD.start IS NOT NEW.start OR OLD.room IS NOT NEW.room OR OLD.title IS NOT NEW.title
    BEGIN DELETE FROM decisions WHERE talk=NEW.id; END;
    CREATE TRIGGER IF NOT EXISTS invalidate_format AFTER UPDATE OF format,width,speaker ON program
    WHEN OLD.format IS NOT NEW.format OR OLD.width IS NOT NEW.width OR OLD.speaker IS NOT NEW.speaker
    BEGIN DELETE FROM decisions WHERE talk=NEW.talk; END;
    CREATE TRIGGER IF NOT EXISTS invalidate_duration AFTER UPDATE OF duration,address,floor ON details
    WHEN OLD.duration IS NOT NEW.duration OR OLD.address IS NOT NEW.address OR OLD.floor IS NOT NEW.floor
    BEGIN DELETE FROM decisions WHERE talk=NEW.talk; END;
    """)
    db.execute("BEGIN IMMEDIATE")
    data = dataset(variant)
    revision = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    current = db.execute("SELECT * FROM edition").fetchone()
    if current:
        if current[0] != variant:
            raise ValueError("Use a separate CONFERENCE_DIR for a different variant")
        if current[1] == revision:
            return
    talks, rooms, theses, rules = data
    for t in talks:
        code = t["id"]
        r = rooms[t["room"]] if t["format"] != "онлайн" else {}
        db.execute(
            """INSERT INTO talks VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
        title=excluded.title,start=excluded.start,room=excluded.room,capacity=excluded.capacity,abstract=excluded.abstract""",
            (
                code,
                t["title"],
                t["start"],
                t["room"],
                r.get("capacity", 0),
                t["abstract"],
            ),
        )
        db.execute(
            """INSERT INTO program VALUES(?,?,?,?,?) ON CONFLICT(talk) DO UPDATE SET
               track=excluded.track, speaker=excluded.speaker, format=excluded.format,width=excluded.width""",
            (code, t["track"], t["speaker"], t["format"], r.get("width", 1)),
        )
        db.execute(
            "INSERT OR REPLACE INTO proceedings VALUES(?,?)", (code, theses[code])
        )
        db.execute(
            """INSERT INTO details VALUES(?,?,?,?,?) ON CONFLICT(talk) DO UPDATE SET
               address=excluded.address,floor=excluded.floor,duration=excluded.duration,online_limit=excluded.online_limit""",
            (code, r.get("address"), r.get("floor"), t["duration"], t["online_limit"]),
        )
    db.executemany("INSERT OR REPLACE INTO documents VALUES(?,?)", rules.items())
    if current is None:
        db.executemany(
            "INSERT OR IGNORE INTO bookings VALUES(?,?)", [("u2", "talk-003"), ("u3", "talk-006")]
        )
        seed_occupancy(db, {t["id"]: t for t in talks})
    db.execute("INSERT OR IGNORE INTO places SELECT person,talk,'1A' FROM bookings")
    db.executemany(
        "INSERT OR IGNORE INTO people VALUES(?,?)",
        [(f"sim{i}", f"test{i}@example.test") for i in range(50)],
    )
    db.execute("DELETE FROM edition")
    db.execute("INSERT INTO edition VALUES(?,?)", (variant, revision))
