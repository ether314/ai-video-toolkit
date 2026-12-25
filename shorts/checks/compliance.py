"""May this video be posted? AI disclosure, rights to the material, post text limits and risky claims.

These read what is known about the video (`media.meta`, usually <name>.meta.json), not its pixels or sound:

    title, caption              text
    hashtags                    a list of tags, or one string; "#" is optional
    script, say, narration      what is said: text, or a list of lines
    timeline                    the plan that was drawn: its on-screen texts, and the files its clips and tracks use
    ai_generated                true / false: is any of it AI-made (an asset may say so too)
    ai_disclosure               true: the post will be labeled as AI-made
    ai_persona                  true: an AI person or character is the one speaking
    assets                      a record per asset: path, source, license, ai_generated (shorts.assets.Asset)
    credits                     records as edit.py fetch writes them (filename, provider, license) count too

A check with nothing to read says `skipped`, never `pass`. A value of the wrong type is an error.

What these do not do. `rights` checks that a source and a license are on record, not that the license allows the use.
The wording checks are guesses (word patterns, English only) over written text: speech is not transcribed, and they
can miss a claim or flag a harmless one. That is why they only warn unless the video says it is AI-made (or, for
advice, spoken by an AI persona). Text that does not look English is `skipped` when nothing is found, but that is
judged by counting common English words: short text, text mixed with English and languages that share some of those
words ("to", "is") can still pass. Post limits come from data/platforms.json (group "post"); sources and confidence
are in docs/research/platforms.md sections 1 and 3.
"""
from __future__ import annotations

import os
import re

from shorts.checks import check, failed, passed, skipped, warned

# every meta key these checks read: the post kit writes each into its video.meta.json, so a re-check agrees
META_KEYS = ("title", "caption", "hashtags", "script", "say", "narration", "timeline", "ai_generated",
             "ai_disclosure", "ai_persona", "assets", "credits")
_NO_LICENSE = {"", "unknown", "unknown license", "none", "null", "n/a", "tbd", "todo", "?", "-"}
_SEAM = "\v"              # marks where one caption ends and the next begins: white space, but not a line break
# common English words, without those that are also everyday words elsewhere ("in", "a", "on", "was")
_ENGLISH = frozenset("""the you your is are and to of this that these it its it's for with my our they their what which
how why when not don't have has be from here there about i'm you're""".split())


# ------------------------------------------------------------------ reading meta
def _flag(data: dict, key: str) -> bool | None:
    value = data.get(key)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"meta {key} must be true or false, not {value!r}")
    return value


def _text(data: dict, key: str) -> str:
    value = data.get(key)
    if value is None:
        return ""
    if isinstance(value, list) and all(isinstance(line, str) for line in value):
        return "\n".join(value)
    if not isinstance(value, str):
        raise ValueError(f"meta {key} must be text")
    return value


def _dicts(value, what: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"meta {what} must be a list of records")
    return value


def _timeline(meta: dict) -> dict:
    value = meta.get("timeline")
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("meta timeline must be an object")
    return value


def _used(meta: dict) -> list[str]:
    """The files the timeline draws or plays, each once."""
    plan = _timeline(meta)
    items = _dicts(plan.get("clips"), "timeline clips") + _dicts(plan.get("tracks"), "timeline tracks")
    return list(dict.fromkeys(str(item["src"]) for item in items if item.get("src")))


def _records(meta: dict) -> list:
    credits = meta.get("credits")            # may also be plain credit lines, which are no record of a license
    extra = [item for item in credits if isinstance(item, dict)] if isinstance(credits, list) else []
    return _dicts(meta.get("assets"), "assets") + extra


def _named(record: dict) -> str:
    return str(record.get("path") or record.get("file") or record.get("filename") or "")


def _records_for(src: str, used: list, records: list, folder) -> list:
    """The records about one file. A record with a bare name (credits.json) stands for the file of that name,
    but only when the timeline uses no other file of that name."""
    def full(path):
        return os.path.normpath(os.path.join(folder, path))

    name = os.path.basename(src)
    alone = sum(os.path.basename(other) == name for other in used) == 1
    return [r for r in records if _named(r) and (full(_named(r)) == full(src) or (alone and _named(r) == name))]


def recorded_clean(records: list, used: list, folder) -> bool:
    """There are records, each says not AI-made, and every file the video uses has one."""
    return (bool(records) and all(record.get("ai_generated") is False for record in records)
            and all(_records_for(src, used, records, folder) for src in used))


def _ai_made(media) -> bool | None:
    """None when it is not known."""
    meta = media.meta
    flag, persona = _flag(meta, "ai_generated"), _flag(meta, "ai_persona")
    records, used = _records(meta), _used(meta)
    marks = [_flag(record, "ai_generated") for record in records]
    if flag or persona or True in marks:
        return True
    if flag is False:
        return False
    return False if recorded_clean(records, used, media.path.parent) else None


# ------------------------------------------------------------------ AI disclosure and rights
@check("compliance.ai_disclosure", category="compliance", summary="AI-made footage is disclosed as such",
       needs=(), weight=2.0)
def ai_disclosure(media):
    made, disclosed = _ai_made(media), _flag(media.meta, "ai_disclosure")
    if disclosed:
        return passed("disclosed as AI-made", measured=True)
    if made:
        return failed("AI-made, but not marked to be disclosed: set ai_disclosure and turn on the platform's AI label",
                      measured=False, expected="ai_disclosure: true")
    if made is None:
        return skipped("no record of whether any of it is AI-made")
    return passed("not AI-made")


def _licensed(record: dict) -> bool:
    source = record.get("source") or record.get("provider")
    license_ = record.get("license")
    return (isinstance(source, str) and bool(source.strip())
            and isinstance(license_, str) and license_.strip().lower() not in _NO_LICENSE)


@check("compliance.rights", category="compliance", summary="Every asset has a source and a license on record",
       needs=(), weight=2.0)
def rights(media):
    records, used = _records(media.meta), _used(media.meta)
    if not records and not used:
        return skipped("no record of what the video is made of")
    folder = media.path.parent
    lacking, covered = [], []
    for src in used:
        about = _records_for(src, used, records, folder)
        if any(_licensed(record) for record in about):
            covered += about
        else:
            lacking.append(src)
    # Listed assets count though no clip or track names them. Credits count only when no file is named at all:
    # credits.json also lists downloads the video did not use.
    for record in _dicts(media.meta.get("assets"), "assets") if used else records:
        if not _licensed(record) and record not in covered:
            name = _named(record) or "an unnamed asset"
            if not any(os.path.basename(name) == os.path.basename(src) for src in lacking):
                lacking.append(name)
    if lacking:
        names = ", ".join(os.path.basename(name) for name in lacking[:5])
        return failed(f"no source and license on record for {len(lacking)} asset(s): {names}",
                      measured=len(lacking), expected="a source and a license for every asset")
    return passed(measured=0)


# ------------------------------------------------------------------ post text limits
_TAGS = re.compile(r"(?<![\w&#])(?:#\w+)+")               # "#a#b" is two
_MENTION = re.compile(r"(?<![\w@.])@(\w(?:[\w.]*\w)?)")


def _length(text: str) -> int:
    """UTF-16 units, as TikTok counts them: an emoji is two."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def is_tag(word: str) -> bool:
    """"#1" in "the #1 reason" is not a tag; a year is."""
    return not word.isdigit() or len(word) >= 4


def _inline_tags(text: str) -> list[str]:
    return [tag for run in _TAGS.findall(text) for tag in run.split("#")[1:] if is_tag(tag)]


def _declared_tags(meta: dict) -> list[str]:
    value = meta.get("hashtags")
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[\s,]+|(?=#)", value)
    if not isinstance(value, list) or not all(isinstance(tag, str) for tag in value):
        raise ValueError("meta hashtags must be a list of tags or a string")
    return [tag.strip().lstrip("#") for tag in value if tag.strip().lstrip("#")]


@check("compliance.post_limits", category="compliance",
       summary="Caption, title, hashtags and mentions within the platform's limits", needs=())
def post_limits(media):
    meta, spec = media.meta, media.spec
    title, caption, declared = _text(meta, "title"), _text(meta, "caption"), _declared_tags(meta)
    if not (title or caption or declared):
        return skipped("no title, caption or hashtags to measure")
    in_title, in_caption = _inline_tags(title), _inline_tags(caption)
    # listed tags the caption does not already hold are posted after it
    after = [tag for tag in declared if tag.lower() not in {t.lower() for t in in_caption}]
    posted = " ".join(filter(None, [caption, " ".join(f"#{tag}" for tag in after)]))
    titled = {t.lower() for t in in_title}
    tags = len(in_title) + len(in_caption) + sum(is_tag(tag) and tag.lower() not in titled for tag in after)
    measured = {"caption_chars": _length(posted), "title_chars": _length(title), "hashtags": tags,
                "mentions": len(_MENTION.findall(posted))}

    limits = {"caption_chars": spec.get("post", "max_caption_chars", 2200),
              "title_chars": spec.get("post", "max_title_chars", 100),
              "hashtags": spec.get("post", "max_hashtags", 5),
              "mentions": spec.get("post", "max_mentions")}                   # not every platform has one
    words = {"caption_chars": "caption characters", "title_chars": "title characters"}
    expected = ", ".join(f"{words.get(key, key)} <= {limit}" for key, limit in limits.items() if limit is not None)
    over = [f"{measured[key]} {words.get(key, key)} (at most {limit})"
            for key, limit in limits.items() if limit is not None and measured[key] > limit]
    if over:
        return failed("; ".join(over), measured=measured, expected=expected)
    low, high = spec.get("post", "good_hashtags", [3, 5])
    if (caption or "hashtags" in meta) and not low <= tags <= high:
        return warned(f"{tags} hashtags; {low} to {high} is the usual advice", measured=measured,
                      expected=f"{low}-{high} hashtags")
    return passed(measured=measured, expected=expected)


# ------------------------------------------------------------------ risky claims
def _on_screen(meta: dict) -> list:
    """The timeline's texts, in the order they are shown."""
    return sorted(_dicts(_timeline(meta).get("texts"), "timeline texts"), key=lambda t: t.get("start") or 0)


def _plain(text: str) -> str:
    return text.replace("\u2019", "'")


def _written(meta: dict, seam: str = " ") -> list[str]:
    """Every piece of text that will be read or heard. Captions on screen are read on as one passage, joined by
    `seam`."""
    fields = [_text(meta, key) for key in ("title", "caption", "script", "say", "narration")]
    fields.append(" ".join(_declared_tags(meta)))
    captions = []
    for item in _on_screen(meta):
        (captions if item.get("role", "caption") == "caption" else fields).append(_text(item, "text"))
    fields.append(seam.join(captions))
    return [_plain(field) for field in fields if field.strip()]


def _readable(meta: dict) -> str:
    """Why finding nothing proves nothing, or "" when it does. Judged on the prose: hashtags and mentions are often
    English on a post that is not."""
    prose = " ".join(_written({**meta, "hashtags": None}))
    letters = [c for c in re.sub(r"[#@]\w+", " ", prose) if c.isalpha()]
    if not letters:
        return "no written text to read"
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.sub(r"[#@]\w+", " ", prose).lower())
    # Spanish or German is ASCII too; a few words are too few to tell
    foreign = len(words) > 5 and 7 * sum(word in _ENGLISH for word in words) < len(words)
    if foreign or 2 * sum(c.isascii() for c in letters) <= len(letters):
        return "only English wording can be checked"
    return ""


_START = r"(?:^|(?<=[.!?:] )|(?<=\n))"
_ADVICE = re.compile("|".join((
    r"\byou (?:should|must|ought to|need to|have to|gotta|had better)\b",
    r"\b(?:should|must) (?:buy|sell|invest|vote|sue|file|stop|start|avoid|eat|drink|take|sign|refinance)\b",
    r"\b(?:do not|don't|never|always) (?:buy|sell|invest|vote|sue|file|sign|take|pay|eat|drink|trust|vaccinate)\b",
    # like the banner below, an imperative may open after an emoji or a quote mark
    _START + r"[^\w.!?\n]*(?:just )?"
    r"(?:buy|sell|invest in|vote (?:for|against|yes|no)|sue|stop taking|start taking|refinance)\b",
    _START + r"[^\w.!?\n]*take (?:this|these|one|two|\d+)\b",
    r"\b(?:i recommend|my advice)\b",
    r"\bguaranteed (?:returns?|profits?|income|cure)\b",
    r"\b(?:cures?|reverses?|heals?) (?:your )?(?:diabetes|cancer|arthritis|anxiety|depression|high blood pressure)\b",
)), re.IGNORECASE)

_TOPICS = {
    "health": re.compile(
        r"\b(?:doctors?|medications?|medicines?|meds|pills?|dosages?|doses?|vaccin\w*|cancer|diabet\w*|"
        r"blood pressure|cholesterol|symptoms?|diagnos\w*|treatments?|therapy|supplements?|vitamins?|weight loss|"
        r"lose weight|diet|fasting|detox|depression|anxiety|arthritis|illness|disease|infection)\b", re.IGNORECASE),
    "legal": re.compile(
        r"\b(?:lawyers?|attorneys?|lawsuits?|sue (?:your|them|him|her|the)|court|contracts?|legal\w*|illegal\w*|"
        r"police|arrest\w*|tenants?|landlords?|visa|immigration|custody|divorce)\b", re.IGNORECASE),
    "finance": re.compile(
        r"\b(?:invest\w*|stocks?|crypto\w*|bitcoin|ethereum|loans?|debts?|mortgage|tax(?:es)?|retirement|401k|"
        r"savings|credit score|insurance|trading|profits?|returns)\b", re.IGNORECASE),
    # "vote for your favorite" is how a this-or-that asks for comments: a vote alone is not politics
    "political": re.compile(
        r"(?i:\b(?:elections?|ballot|candidates?|senator|president|prime minister|congress|parliament|governor|"
        r"mayor|referendum|democrats?|republicans?)\b|\bvote (?:yes|no) on\b)|"
        r"\b[Vv]ote (?:for|against) (?!(?:Your|The|This|Team|Which|One|A)\b)[A-Z]"),
}


def _advice(fields: list) -> tuple[list, list]:
    """(topics, excerpts): advice wording and its topic in one sentence or two neighboring ones. A new line or
    caption may open a sentence (the one before often has no full stop), or carry on the phrase before it."""
    topics, excerpts = set(), []
    for field in fields:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", field) if s.strip()]
        for i in range(len(sentences)):
            pair = sentences[i:i + 2]
            read = " ".join(pair).replace(_SEAM, " ")
            opened = "\n".join(pair).replace(_SEAM, "\n")
            found = [topic for topic, pattern in _TOPICS.items() if pattern.search(read)]
            if found and (_ADVICE.search(read) or _ADVICE.search(opened)):
                topics.update(found)
                excerpts.append(read[:100])
                break
    return sorted(topics), excerpts[:3]


@check("compliance.expert_advice", category="compliance",
       summary="No AI persona giving health, legal, money or political advice", needs=(), weight=1.5)
def expert_advice(media):
    made, persona = _ai_made(media), _flag(media.meta, "ai_persona")
    if persona is False or (persona is None and made is False):
        return passed("no AI persona")
    topics, excerpts = _advice(_written(media.meta, seam=_SEAM))
    if not topics:
        why_not = _readable(media.meta)
        if why_not:
            return skipped(why_not)
        return passed("no advice wording in the written text (English patterns; speech is not read)")
    message = f"reads as {', '.join(topics)} advice: \"{excerpts[0]}\""
    expected = "no expert advice from an AI persona"
    if persona:
        return failed(message + " (from an AI persona)", measured=excerpts, expected=expected)
    return warned(message + " (not allowed if an AI persona says it: set ai_persona)", measured=excerpts,
                  expected=expected)


_DECEPTIVE = {
    "invented news": re.compile(
        # a "BREAKING:" banner opens a line or sentence, maybe after an emoji: "my heart is breaking!" is no banner
        _START + r"[^\w.!?\n]*breaking\s*[:!|]|"
        r"(?<![\w-])breaking[\s_-]*news\b|\bthis just in\b|\bjust in\s*:|\bnews ?(?:flash|alert)\b|"
        r"\bofficials? (?:have |has )?(?:confirm|announce)(?:s|ed)?\b|\b(?:has|have) officially "
        r"(?:announced|confirmed)\b|\bleaked (?:footage|video|audio|clip)\b", re.IGNORECASE),
    "impersonation": re.compile(
        r"(?i:\bofficial (?:account|page|channel|statement|announcement) (?:of|from|by)\b|"
        r"\b(?:i am|i'm|this is) (?:your |the )?(?:president|prime minister|senator|governor|mayor|pope)\b(?!'s)|"
        r"\b(?:a )?message from (?:your |the )?(?:president|prime minister)\b)|"
        r"\b(?:I am|I'm|i am|i'm) the real [A-Z]\w+"),
}


@check("compliance.deceptive_wording", category="compliance",
       summary="No invented-news or impersonation wording", needs=(), weight=1.5)
def deceptive_wording(media):
    made = _ai_made(media)
    fields = _written(media.meta)
    # each on-screen text also by itself: a banner may open a caption in the middle of the joined passage
    fields += [_plain(_text(item, "text")) for item in _on_screen(media.meta)]
    found = [(kind, match.group(0).strip()) for field in fields for kind, pattern in _DECEPTIVE.items()
             for match in pattern.finditer(field)]
    if not found:
        why_not = _readable(media.meta)
        if why_not:
            return skipped(why_not)
        return passed("no news or impersonation wording in the written text (English patterns; speech is not read)")
    kinds = " and ".join(sorted({kind for kind, _ in found}))
    words = list(dict.fromkeys(word for _, word in found))[:3]
    message = f"{kinds} wording: {', '.join(repr(word) for word in words)}"
    result = failed if made else warned
    return result(message + (" on AI-made material" if made else ""), measured=words,
                  expected="nothing that passes for real news or a real person")
