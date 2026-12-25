"""This or that: a split screen with one choice above and one below, a 3-2-1 timer between them, then
"comment your picks".

    python shorts.py make this_or_that --assets photos/ --option rounds=pairs.json

    [{"a": "Beach", "b": "Mountains", "a_image": "sea.jpg", "b_image": "peak.jpg"},
     {"a": "Coffee", "b": "Tea", "pick": "b"}]

`a_image`, `b_image` and `pick` may be left out. A `pick` ("a" or "b") is your own choice, shown as "OUR PICK"
when the timer ends; without one the round ends on "LOCKED IN". No share of votes is ever shown: there is none to
know. The file may also set title, hook, prompt and hashtags (see _games.py). --seconds stretches the endings.
"""
from __future__ import annotations

from shorts.formats import video_format
from shorts.formats import _games as games

ID = "this_or_that"
READ_S = 0.8
FIRST_READ_S = 1.5                    # the hook is on screen with the first pair
_KEYS = ("a", "b", "a_image", "b_image", "pick")


def _round(item: dict, number: int) -> dict:
    where = f"round {number}"
    pick = item.get("pick")
    if pick is not None and str(pick).lower() not in ("a", "b"):
        raise ValueError(f'{where}: pick must be "a" or "b"')
    return {"a": games.words(item["a"], f"{where}: a", 28), "b": games.words(item["b"], f"{where}: b", 28),
            "a_image": item.get("a_image"), "b_image": item.get("b_image"),
            "pick": None if pick is None else str(pick).lower()}


@video_format(ID, summary="Split screen pairs with a 3-2-1 timer: comment your picks")
def build(assets, options):
    rounds, settings = games.load(options, _KEYS, ("a", "b"))
    rounds = [_round(item, number) for number, item in enumerate(rounds, 1)]
    hook = games.words(settings.get("hook", "THIS OR THAT?"), "the hook", 28)
    prompt = games.words(settings.get("prompt", "Comment your picks"), "the prompt", 60)
    pictures = games.Pictures(assets, [r[key] for r in rounds for key in ("a_image", "b_image")],
                              options.get("seed", 0))
    timer = games.COUNT * games.STEP
    fixed = games.OUTRO + len(rounds) * (READ_S + timer) + (FIRST_READ_S - READ_S)
    hold = games.hold_for(options, len(rounds), fixed, 1.0, 0.6, 4.0)

    game = games.Game(ID)
    for i, item in enumerate(rounds):
        # a named half is settled first, so that the dealt one can differ from it
        below = pictures.get(item["b_image"]) if item["b_image"] not in (None, "") else None
        above = pictures.get(item["a_image"], avoid=below)
        below = below or pictures.get(avoid=above)
        read = READ_S if i else FIRST_READ_S
        outro = games.OUTRO if i == len(rounds) - 1 else 0.0
        start = game.now
        length = read + timer + hold
        for asset, region in ((above, games.TOP), (below, games.BOTTOM)):
            game.picture(asset, length + outro, region=region, transition="slide" if i else "cut")
        game.text(hook if i == 0 else "OR", start, read, "caption", "lower")
        game.sound("pop", start)
        done = game.countdown(start + read, "lower")
        for side, position in (("a", "upper"), ("b", "bottom")):
            chosen = item["pick"] == side
            seconds = length if item["pick"] is None or chosen else read + timer
            game.text(item[side], start, read + timer if chosen else seconds, "label", position)
            if chosen:
                game.text(item[side], done, hold, "label", position, lit=True)
        game.text("OUR PICK" if item["pick"] else "LOCKED IN", done, hold, "caption", "lower")
        game.sound("ding", done)
        game.said.append(f"{item['a']} or {item['b']}?")
        game.now = round(start + length, 3)
    game.prompt(prompt, "lower")
    return game.finish(assets, options, settings, prompt, ("thisorthat", "wouldyourather", "poll"))
