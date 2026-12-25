"""Myth or fact: a claim, a 3-2-1 timer to guess, the verdict stamped on it with up to two lines of why.

    python shorts.py make myth_vs_fact --assets photos/ --option rounds=myths.json

    [{"claim": "Lightning never strikes twice", "verdict": "myth",
      "why": ["Tall towers are hit many times a year", "A strike does not protect a spot"], "image": "sky.jpg"}]

`verdict` is "myth" or "fact" and is yours: nothing here checks that a claim or its reason is true. `why` (one
line, or a list of two) and `image` may be left out. The file may also set title, hook, prompt and hashtags (see
_games.py). --seconds stretches the time the verdict stays.
"""
from __future__ import annotations

from shorts.formats import video_format
from shorts.formats import _games as games

ID = "myth_vs_fact"
READ_S = 1.5
_KEYS = ("claim", "verdict", "why", "image")
_QUESTION = "MYTH OR FACT?"


def _round(item: dict, number: int) -> dict:
    where = f"round {number}"
    verdict = str(item["verdict"]).strip().lower()
    if verdict not in ("myth", "fact"):
        raise ValueError(f'{where}: verdict must be "myth" or "fact", not {item["verdict"]!r}')
    why = item.get("why")
    why = [] if why in (None, "", []) else why if isinstance(why, list) else [why]
    if len(why) > 2:
        raise ValueError(f"{where}: why takes at most two lines")
    return {"claim": games.words(item["claim"], f"{where}: the claim", 48), "verdict": verdict.upper(),
            "why": [games.words(line, f"{where}: why", 44) for line in why], "image": item.get("image")}


@video_format(ID, summary="Myth or fact: guess on a 3-2-1 timer, then the verdict and why")
def build(assets, options):
    rounds, settings = games.load(options, _KEYS, ("claim", "verdict"))
    rounds = [_round(item, number) for number, item in enumerate(rounds, 1)]
    hook = games.words(settings.get("hook", _QUESTION), "the hook", 28)
    prompt = games.words(settings.get("prompt", "How many did you get? Comment"), "the prompt", 60)
    pictures = games.Pictures(assets, [r["image"] for r in rounds], options.get("seed", 0))
    ask = READ_S + games.COUNT * games.STEP
    hold = games.hold_for(options, len(rounds), games.INTRO + games.OUTRO + len(rounds) * ask, 4.0, 3.0, 8.0)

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
        role = "caption" if len(item["claim"]) <= 24 else "label"
        game.text(item["claim"], start, ask + hold, role, "top")
        game.text(_QUESTION, start, ask, "caption", "center")
        game.countdown(start + READ_S, "bottom")
        game.text(item["verdict"], reveal, hold, "title", "upper", lit=True)
        game.sound("buzz" if item["verdict"] == "MYTH" else "ding", reveal)
        for line, position, after in zip(item["why"], ("center", "lower"), (0.4, 0.35 * hold)):
            game.text(line, reveal + after, hold - after, "label", position)
        game.said += [item["claim"], f"{item['verdict'].capitalize()}.", *item["why"]]
        outro = games.OUTRO if i == len(rounds) - 1 else 0.0
        game.picture(asset, hold + outro, start=reveal, transition="flash", motion="zoom_out")
        game.now = round(reveal + hold, 3)
    game.prompt(prompt, "center")
    return game.finish(assets, options, settings, prompt, ("mythvsfact", "facts", "didyouknow"))
