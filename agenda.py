"""Проверка формальных условий по всей программе до ранжирования."""
from contracts import Result
from retrieval import terms


def matches_format(row, attendance):
    return attendance == "любой" or row["format"] in (attendance, "гибрид")


def explain(rows, args):
    """Есть доказательство несовместимости по метаданным, независимо от полноты top-k."""
    in_format = [t for t in rows if matches_format(t, args.attendance)]
    window = [t for t in rows if args.after <= t["start"] < args.before]
    if in_format and window:
        text = (f"С {args.after} до {args.before} есть выступления, но ни одно из них "
                f"нельзя посетить {args.attendance}.")
        examples = [window[0]]
    elif not in_format:
        text = f"В этой подборке нет докладов с возможностью участвовать {args.attendance}."
        examples = [rows[0]]
    else:
        mode = {"онлайн": " с трансляцией", "очно": " с участием в зале", "любой": ""}[args.attendance]
        interval = (f"с {args.after}" if args.before == "23:59" else
                    f"до {args.before}" if args.after == "00:00" else f"с {args.after} до {args.before}")
        text = f"По заданным условиям {interval} не начинается ни один доклад{mode}."
        examples = []
    if in_format:
        earlier = [t for t in in_format if t["start"] < args.after]
        later = [t for t in in_format if t["start"] >= args.before]
        if earlier:
            examples.append(earlier[-1])
        if later:
            examples.append(later[0])
    for t in examples:
        text += f" «{t['title']}» ({t['speaker']}) — {t['start']}, формат «{t['format']}»."
    return Result(status="clarify", text=text + " Можно изменить время или формат?",
                  sources=[t["id"] for t in examples])


def subset(args, talks, previous):
    """Сужаем только по явным условиям, выбранным планировщиком."""
    rows = sorted(talks.values(), key=lambda t: (t["start"], t["id"]))
    if args.position:
        focus = [i for i in previous if i in talks]
        if args.position > len(focus):
            return Result(status="clarify", text="Какой доклад вы имеете в виду? Уточните название.")
        rows = [talks[focus[args.position - 1]]]
    if args.track:
        rows = [t for t in rows if terms(t["track"]) == terms(args.track)]
    if args.title:
        rows = [t for t in rows if terms(t["title"]) == terms(args.title)]
    if not rows:
        return Result(status="clarify", text="Не удалось сопоставить запрос с программой. Уточните название доклада или секции.")
    eligible = [t for t in rows if matches_format(t, args.attendance)
                and args.after <= t["start"] < args.before]
    if not eligible:
        return explain(rows, args)
    if args.list_track:
        if not args.track:
            return Result(status="clarify", text="Какую секцию перечислить?")
        lines = [f"Секция «{eligible[0]['track']}». Подходящих докладов — {len(eligible)}."]
        for i, t in enumerate(eligible, 1):
            where = f", зал {t['room']}" if t["format"] != "онлайн" else ""
            lines.append(f"{i}. {t['start']}–{t['finish']} «{t['title']}», {t['speaker']} ({t['format']}{where}).")
        return Result(status="answer", text="\n".join(lines), sources=[t["id"] for t in eligible])
    return {t["id"]: t for t in eligible}
