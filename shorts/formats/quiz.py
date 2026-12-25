"""Guess the answer: a question, a 3-2-1 timer, the reveal, then "comment your score".

    python shorts.py make quiz --assets photos/ --option rounds=quiz.json

    [{"question": "Which city is this?", "options": ["Paris", "Rome", "Oslo"], "answer": "Rome", "image": "a.jpg"},
     {"question": "How many legs has a spider?", "answer": "Eight"}]

`options` (2 or 3) may be left out. With them, `answer` is one of them or its letter (A, B, C). `image` may be
left out. The file may also set title, hook, prompt and hashtags (see _games.py). --seconds stretches the reveals.
"""
from __future__ import annotations

from shorts.formats import video_format
from shorts.formats import _games as games

ID = "quiz"
READ_S = 1.5                          # to read the question before the timer starts
_KEYS = ("question", "options", "answer", "image")
_LETTERS = "ABC"
_SLOTS = ("upper", "center", "lower")


def _round(item: dict, number: int) -> dict:
    where = f"round {number}"
    question = games.words(item["question"], f"{where}: the question", 48)
    choices = item.get("options")
    if choices is None:
        answer = games.words(item["answer"], f"{where}: the answer", 28)
        return {"question": question, "options": [], "answer": answer, "right": None, "image": item.get("image")}
    if not isinstance(choices, list) or not 2 <= len(choices) <= len(_LETTERS):
        raise ValueError(f"{where}: options must be a list of 2 or {len(_LETTERS)} answers")
    choices = [games.words(c, f"{where}: an option", 24) for c in choices]
    if len({c.casefold() for c in choices}) != len(choices):
        raise ValueError(f"{where}: two options are the same")
    given = " ".join(str(item["answer"]).split()).casefold()
    right = next((i for i, c in enumerate(choices) if c.casefold() == given), None)
    if right is None and len(given) == 1 and given.upper() in _LETTERS[:len(choices)]:
        right = _LETTERS.index(given.upper())
    if right is None:
        raise ValueError(f"{where}: the answer {item['answer']!r} is none of the options")
    return {"question": question, "options": [f"{_LETTERS[i]}. {c}" for i, c in enumerate(choices)],
            "answer": choices[right], "right": right, "image": item.get("image")}


@video_format(ID, summary="Guess the answer: 3-2-1 timer, reveal, comment your score")
def build(assets, options):
    rounds, settings = games.load(options, _KEYS, ("question", "answer"))
    rounds = [_round(item, number) for number, item in enumerate(rounds, 1)]
    hook = games.words(settings.get("hook", "QUIZ TIME"), "the hook", 28)
    prompt = games.words(settings.get("prompt", "Comment your score"), "the prompt", 60)
    pictures = games.Pictures(assets, [r["image"] for r in rounds], options.get("seed", 0))
    ask = READ_S + games.COUNT * games.STEP
    hold = games.hold_for(options, len(rounds), games.INTRO + games.OUTRO + len(rounds) * ask, 2.0, 1.0, 6.0)

    game = games.Game(ID)
    for i, item in enumerate(rounds):
        asset = pictures.get(item["image"])
        lead = games.INTRO if i == 0 else 0.0
        game.picture(asset, lead + ask, transition="slide" if i else "cut")
        if i == 0:
            game.text(hook, 0.0, games.INTRO, "hook", "center")
            game.sound("pop", 0.0)
        start = game.now + lead
        reveal = round(start + ask, 3)
        role = "caption" if len(item["question"]) <= 24 else "label"
        game.text(item["question"], start, ask + hold, role, "top")
        for slot, choice in zip(_SLOTS, item["options"]):
            game.text(choice, start, ask, "label", slot)
        game.countdown(start + READ_S, "bottom")
        answer = item["options"][item["right"]] if item["options"] else item["answer"]
        game.text(answer, reveal, hold, "label" if item["options"] else "caption",
                  _SLOTS[item["right"]] if item["options"] else "center", lit=True)
        game.sound("ding", reveal)
        game.said += [item["question"], *item["options"], f"Answer: {item['answer']}"]
        outro = games.OUTRO if i == len(rounds) - 1 else 0.0
        game.picture(asset, hold + outro, start=reveal, transition="flash", motion="zoom_out")
        game.now = round(reveal + hold, 3)
    game.prompt(prompt, "center")
    return game.finish(assets, options, settings, prompt, ("quiz", "trivia", "guess"))
