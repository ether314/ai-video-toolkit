"""Runs checks over one video and turns the results into a verdict, a score and a readable report."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from shorts.checks import Result, registry

_POINTS = {"pass": 1.0, "warn": 0.5, "fail": 0.0, "error": 0.0}


@dataclass
class Report:
    path: str
    platform: str
    results: dict               # check id -> Result
    weights: dict               # check id -> weight
    categories: dict            # check id -> category

    def ids(self, *statuses: str) -> list[str]:
        return [ident for ident, result in self.results.items() if result.status in statuses]

    @property
    def verdict(self) -> str:
        """"unchecked" when no check gave an answer: none was selected, or every one was skipped."""
        if not self.ids("pass", "warn", "fail", "error"):
            return "unchecked"
        if self.ids("fail", "error"):
            return "fail"
        return "warn" if self.ids("warn") else "pass"

    @property
    def score(self) -> float:
        """0 to 100: weighted share of checks passed, a warning counting half. Skipped checks do not count."""
        total = sum(self.weights[i] for i, r in self.results.items() if r.status != "skip")
        won = sum(self.weights[i] * _POINTS[r.status] for i, r in self.results.items() if r.status != "skip")
        return round(100 * won / total, 1) if total else 0.0

    def to_dict(self) -> dict:
        return {"path": self.path, "platform": self.platform, "verdict": self.verdict, "score": self.score,
                "results": {i: {**asdict(r), "category": self.categories[i]} for i, r in self.results.items()}}

    def to_markdown(self) -> str:
        headline = "nothing was checked" if self.verdict == "unchecked" else f"{self.verdict.upper()} {self.score:g}/100"
        lines = [f"# Quality report: {headline}", "",
                 f"`{self.path}` for **{self.platform}**", ""]
        order = {"fail": 0, "error": 1, "warn": 2, "pass": 3, "skip": 4}
        for ident, r in sorted(self.results.items(), key=lambda item: (order[item[1].status], item[0])):
            detail = r.message or (f"measured {r.measured}" if r.measured is not None else "")
            if r.expected and r.status != "pass":
                detail += f" (expected {r.expected})"
            lines.append(f"- **{r.status.upper()}** `{ident}` {detail}".rstrip())
        return "\n".join(lines) + "\n"


def run_checks(media, only: list[str] | None = None, skip: list[str] | None = None) -> Report:
    """`only` and `skip` take check ids or categories."""
    def matches(item, names) -> bool:
        return item.id in names or item.category in names

    results, weights, categories = {}, {}, {}
    for ident, item in registry.all().items():
        if (only and not matches(item, only)) or (skip and matches(item, skip)):
            continue
        weights[ident], categories[ident] = item.weight, item.category
        missing = [need for need in item.needs if getattr(media, need) is None]
        if missing:
            results[ident] = Result("skip", f"no {' or '.join(missing)} stream")
        elif item.formats and media.meta.get("format") not in item.formats:
            results[ident] = Result("skip", "not for this format")
        else:
            try:
                results[ident] = item.run(media)
            except Exception as error:      # a broken check is reported, never silently passed
                results[ident] = Result("error", f"{type(error).__name__}: {error}")
    for name, why in registry.broken.items():
        results[name], weights[name], categories[name] = Result("error", f"did not load: {why}"), 1.0, "delivery"
    return Report(str(media.path), media.spec.name, results, weights, categories)
