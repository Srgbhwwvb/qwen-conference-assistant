import sqlite3
from pathlib import Path
from contextlib import contextmanager

import os


def variant_number():
    assigned = Path(__file__).parent / "data" / "variant.json"
    default = assigned.read_text(encoding="utf8") if assigned.exists() else "217"
    return int(os.getenv("CONFERENCE_SEED", default))


def database_path():
    root = Path(__file__).parent
    variant = variant_number()
    default = root if variant == 217 else root / "variants" / str(variant)
    return Path(os.getenv("CONFERENCE_DIR", default)) / "conference.db"


DATABASE = database_path()


@contextmanager
def connect():
    db = sqlite3.connect(DATABASE, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def prepare():
    DATABASE.parent.mkdir(exist_ok=True, parents=True)
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS talks(
            id TEXT PRIMARY KEY, title TEXT, start TEXT, room TEXT, capacity INTEGER, abstract TEXT);
        CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, body TEXT);
        CREATE TABLE IF NOT EXISTS people(id TEXT PRIMARY KEY, email TEXT);
        CREATE TABLE IF NOT EXISTS organizers(person TEXT PRIMARY KEY REFERENCES people(id));
        CREATE TABLE IF NOT EXISTS bookings(
            person TEXT REFERENCES people(id), talk TEXT REFERENCES talks(id),
            PRIMARY KEY(person,talk));
        CREATE TABLE IF NOT EXISTS turns(
            person TEXT, conversation TEXT, request_id TEXT, question TEXT, result TEXT,
            PRIMARY KEY(person,request_id));
        """)
        # A concurrent worker can bootstrap the database while we wait for this lock.
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM people").fetchone():
            script = Path(__file__).with_name("seed.sql").read_text(encoding="utf8")
            statement = ""
            for line in script.splitlines(keepends=True):
                statement += line
                if sqlite3.complete_statement(statement):
                    db.execute(statement)
                    statement = ""
            if statement.strip():
                raise ValueError("Incomplete SQL seed statement")
        db.commit()

        import program

        program.seed(db, variant_number())


if __name__ == "__main__":
    prepare()
