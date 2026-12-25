"""Would a platform see this as posted before, mass-produced or someone else's?

The platforms' rules are in docs/research/platforms.md section 3. All thresholds are guesses to tune on real
results, overridable in platforms.json, except reuse's 50%, which is the figure in that document.

    originality.reuse     max_share 0.5 (more of the running time than this already delivered fails)

`reuse` compares with the history of delivered videos (shorts/originality.py: `shorts.py delivered add`). It is
skipped, never passed, when there is no earlier post to compare with. The share is of the frames that can be
recognized; flat ones (black, one color) do not count either way.
"""
from __future__ import annotations

from shorts import originality
from shorts.checks import check, failed, passed, skipped


@check("originality.reuse", category="compliance", summary="Mostly footage you have not posted before", weight=1.5)
def reuse(media):
    posts = originality.earlier(media)
    if not posts:
        return skipped(f"no earlier post to compare with in {originality.history_path()} "
                       "(record posted videos with `shorts.py delivered add`)")
    limit = media.spec.get("originality.reuse", "max_share", 0.5)
    found = originality.compare(media, posts)
    expected = f"<= {limit:.0%} of the running time already posted"
    if found.same_file:
        return failed(f"this very file was delivered on {found.source.date} as {found.source.name}: "
                      "posting it again is a re-upload", measured=1.0, expected=expected)
    if not found.frames:
        return skipped("no frame has enough in it to be recognized")
    share = round(found.share, 3)
    if found.source is None:
        return passed(measured=share, expected=expected)
    message = (f"{found.share:.0%} of the picture was posted before, most of it in {found.source.name} "
               f"({found.source.date})")
    if found.share > limit:
        return failed(message, measured=share, expected=expected)
    return passed(message, measured=share, expected=expected)
