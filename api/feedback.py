"""Private feedback queue. Only the local CLI can inspect or resolve flags."""
import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_FLAGS = 10_000


class Flag(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    smiles: str = Field(min_length=1, max_length=499)
    model: str = Field(min_length=1, max_length=100)
    label: str = Field(min_length=1, max_length=100)
    issue: Literal["too_high", "too_low"]


@contextmanager
def queue():
    path = Path(os.environ.get("FEEDBACK_DB") or Path.home() / ".odour-space/feedback.sqlite3")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=3)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS flags (
            id INTEGER PRIMARY KEY,
            submitted_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            structure TEXT NOT NULL, model_smiles TEXT NOT NULL,
            model TEXT NOT NULL, version TEXT NOT NULL, label TEXT NOT NULL,
            issue TEXT NOT NULL CHECK(issue IN ('too_high','too_low')),
            status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','verified','dismissed')),
            reviewed_utc TEXT, evidence TEXT,
            UNIQUE(structure, model, version, label, issue)
        )""")
        yield db


def submit(flag, structure, model_smiles, version):
    with queue() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""INSERT INTO flags (structure, model_smiles, model, version, label, issue)
                      VALUES (?, ?, ?, ?, ?, ?)
                      ON CONFLICT(structure, model, version, label, issue) DO NOTHING""",
                   (structure, model_smiles, flag.model, version, flag.label, flag.issue))
        if db.execute("SELECT count(*) FROM flags").fetchone()[0] > MAX_FLAGS:
            raise OverflowError("Feedback queue full")


def review(flag_id, status, evidence):
    if status not in ("verified", "dismissed") or not evidence.strip():
        raise ValueError("Provide a decision and supporting evidence or a dismissal reason.")
    with queue() as db:
        changed = db.execute("""UPDATE flags SET status=?, evidence=?, reviewed_utc=CURRENT_TIMESTAMP
                                WHERE id=? AND status='pending'""", (status, evidence.strip(), flag_id))
        if not changed.rowcount:
            raise ValueError("No pending flag with that ID.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    show = commands.add_parser("list")
    show.add_argument("--status", choices=["pending", "verified", "dismissed"], default="pending")
    decide = commands.add_parser("review")
    decide.add_argument("id", type=int)
    decide.add_argument("decision", choices=["verified", "dismissed"])
    decide.add_argument("--evidence", required=True)
    args = parser.parse_args()
    if args.command == "list":
        with queue() as db:
            for row in db.execute("SELECT * FROM flags WHERE status=? ORDER BY id", (args.status,)):
                print(json.dumps(dict(row)))
    else:
        try:
            review(args.id, args.decision, args.evidence)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Flag {args.id} marked {args.decision}.")


if __name__ == "__main__":
    main()
