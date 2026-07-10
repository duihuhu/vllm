#!/usr/bin/env python3
"""Generate deterministic GSM8K-style arithmetic word problems."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


SYSTEM = (
    "You are a careful math assistant. Answer the word problem and end "
    "with the final number only."
)


NAMES = [
    "Ava",
    "Ben",
    "Chloe",
    "Diego",
    "Ella",
    "Farah",
    "Gabe",
    "Hana",
    "Ivan",
    "Jia",
]
OBJECTS = [
    "apples",
    "books",
    "stickers",
    "marbles",
    "cookies",
    "pencils",
    "cards",
    "shells",
    "notebooks",
    "toy cars",
]


def make_item(rng: random.Random, index: int) -> dict[str, str]:
    name = rng.choice(NAMES)
    obj = rng.choice(OBJECTS)
    kind = index % 8
    if kind == 0:
        bags = rng.randint(2, 9)
        each = rng.randint(3, 14)
        away = rng.randint(1, bags * each - 1)
        answer = bags * each - away
        prompt = (
            f"{name} has {bags} bags with {each} {obj} in each bag. "
            f"{name} gives away {away} {obj}. How many {obj} are left?"
        )
    elif kind == 1:
        days = rng.randint(3, 9)
        per_day = rng.randint(4, 18)
        extra = rng.randint(2, 30)
        answer = days * per_day + extra
        prompt = (
            f"A shop sells {per_day} {obj} each day for {days} days. "
            f"Then it sells {extra} more {obj}. How many {obj} are sold in total?"
        )
    elif kind == 2:
        start = rng.randint(20, 120)
        add = rng.randint(5, 60)
        remove = rng.randint(1, start + add - 1)
        answer = start + add - remove
        prompt = (
            f"There are {start} {obj} on a table. Workers add {add} "
            f"{obj} and then remove {remove}. How many {obj} are on the table now?"
        )
    elif kind == 3:
        weeks = rng.randint(2, 10)
        save = rng.randint(5, 25)
        spend = rng.randint(1, weeks * save - 1)
        answer = weeks * save - spend
        prompt = (
            f"{name} saves {save} dollars each week for {weeks} weeks. "
            f"Then {name} spends {spend} dollars. How many dollars are left?"
        )
    elif kind == 4:
        trays = rng.randint(2, 12)
        each = rng.randint(5, 16)
        packed = rng.randint(1, trays * each - 1)
        answer = trays * each - packed
        prompt = (
            f"A baker makes {trays} trays of cookies with {each} cookies on each tray. "
            f"The baker packs {packed} cookies into boxes. How many cookies are left unpacked?"
        )
    elif kind == 5:
        passengers = rng.randint(10, 70)
        on = rng.randint(3, 40)
        off = rng.randint(1, passengers + on - 1)
        answer = passengers + on - off
        prompt = (
            f"A bus has {passengers} passengers. At the next stop, {on} people get on "
            f"and {off} people get off. How many passengers are on the bus?"
        )
    elif kind == 6:
        start = rng.randrange(20, 100, 2)
        fraction = rng.choice([2, 4])
        found = rng.randint(3, 35)
        answer = start - start // fraction + found
        prompt = (
            f"{name} has {start} {obj}. {name} gives one {fraction}th of them away "
            f"and then finds {found} more. How many {obj} does {name} have now?"
        )
    else:
        boxes = rng.randint(2, 10)
        each = rng.randint(6, 20)
        sold = rng.randint(1, boxes * each - 1)
        answer = boxes * each - sold
        prompt = (
            f"A farmer has {boxes} boxes of eggs. Each box has {each} eggs. "
            f"The farmer sells {sold} eggs. How many eggs remain?"
        )
    return {
        "system": SYSTEM,
        "prompt": prompt,
        "target": str(answer),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = [make_item(rng, index) for index in range(args.count)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
