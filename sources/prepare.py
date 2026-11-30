"""Собрать русские карточки по планетному справочнику SWAPI."""

import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def card_data(url, cache):
    if cache:
        return json.loads((cache / (url.rsplit("/", 1)[-1] + ".json")).read_text())
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def duration(value, forms):
    n = int(value)
    if n % 10 == 1 and n % 100 != 11:
        word = forms[0]
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        word = forms[1]
    else:
        word = forms[2]
    return f"{n} {word}"


def observations(data):
    if data["rotation_period"] == "unknown":
        rotation = "В справочнике нет измерений периода вращения и длины года."
    else:
        hours = duration(data["rotation_period"], ("час", "часа", "часов"))
        days = duration(data["orbital_period"], ("день", "дня", "дней"))
        rotation = f"Один оборот вокруг оси занимает {hours}. Период обращения по орбите составляет {days}."
    if data["diameter"] in ("0", "unknown"):
        return rotation + " Диаметр в маршрутной карте пока не указан."
    return rotation + f" В маршрутной карте указан диаметр {data['diameter']} км."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="каталог ответов SWAPI в файлах <id>.json")
    args = parser.parse_args()
    records = (ROOT / "sources/field_notes.jsonl").read_text().splitlines()
    mapping = json.loads((ROOT / "terms_map.json").read_text())
    terms = sorted(mapping, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b")
    output = ROOT / "knowledge_base"
    output.mkdir(exist_ok=True)
    for number, line in enumerate(records, 1):
        record = json.loads(line)
        data = card_data(record["url"], args.cache)
        name = data["name"]
        if name != record["name"] or name not in mapping:
            raise ValueError(f"Проверьте название в {record['url']}")
        original = (
            f"# {name}\n\n{record['field_note']}\n\n"
            f"{record['landscape']} {observations(data)}\n"
        )
        text = pattern.sub(lambda match: mapping[match.group()], original)
        if pattern.search(text):
            raise ValueError(f"В карточке осталось исходное имя {name}")
        (output / f"{number:02d}-{record['slug']}.md").write_text(text)


if __name__ == "__main__":
    main()
