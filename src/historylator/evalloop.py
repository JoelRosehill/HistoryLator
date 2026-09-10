"""Stage 8b: three agents arguing about one paragraph until they agree.

The translator drafts, two independent judges try to break the draft, and the
paragraph is only accepted when both fail to. Every rejection sends the
paragraph back to the translator with the specific findings attached.

    stage 1  translate    German -> raw Latvian
    stage 2  grammar      word-level fidelity and Latvian grammar
    stage 3  context      does the story still say what it said

The two judges are deliberately different jobs rather than one judge asked for
more. Stage 2 looks at a short chunk with no surrounding text, because that is
the only way to notice a dropped clause: given the wider story a reader fills
the gap in without seeing it. Stage 3 looks at the whole paragraph plus its
neighbours, because a sentence can be word-perfect and still put the wrong
person on the horse. Neither window catches the other's failures.

Four design points, each of which the loop is wrong without.

**A redo must differ from what it replaces.** Temperature is zero, so asking
the same model the same question returns the same answer and the loop burns
money to converge on nothing. Every redo carries the rejected text and the
findings against it, as constraints.

**A judge cannot approve past a mechanical check.** The glossary, the `[?]`
markers and `validate_latvian` are not opinions and are not put to a vote. A
paragraph failing any of them is rejected whatever the judges say.

**A judge's finding is checked before it is acted on.** Language models asked
to find fault find fault. Every issue must quote the German it concerns, and an
issue quoting German that is not in the source is discarded unread. This costs
nothing and removes most invented findings.

**The loop is bounded and detects its own failure to converge.** Three rounds,
and a text that reappears means the judges are pulling against each other. Both
exits hand the paragraph to the human with the argument attached, which is the
honest outcome; silently accepting round three is not.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from .config import Glossary, glossary, project
from .translate import Backend, Segment, TranslatedSegment, build_prompt, translate_segment
from .validate import count_markers, strip_completion, validate_latvian

log = logging.getLogger(__name__)

GRAMMAR = "grammar"
CONTEXT = "context"

#: Sentence boundary, for splitting a long paragraph into judgeable chunks.
#: Requires the following sentence to start with a capital, so an abbreviation
#: or an initial does not split a sentence in half.
SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])\s+(?=[„\"«'‚“]?[A-ZÄÖÜĀČĒĢĪĶĻŅŠŪŽ])"
)


@dataclass
class Issue:
    """One finding, tied to the German it is about."""

    stage: str
    severity: str          # "blocking" | "minor"
    source_span: str       # the German this concerns, quoted from the source
    target_span: str       # the Latvian it objects to
    problem: str

    @property
    def blocking(self) -> bool:
        return self.severity == "blocking"

    def line(self) -> str:
        return f"[{self.stage}/{self.severity}] {self.source_span!r} -> {self.target_span!r}: {self.problem}"


@dataclass
class Verdict:
    stage: str
    approved: bool
    issues: list[Issue] = field(default_factory=list)
    raw: str = ""
    parse_failed: bool = False
    discarded: int = 0     # issues dropped because their German was invented
    #: Stage 3's pronoun table, kept because it is the most useful thing in the
    #: whole report for a human checking the translation: it says, in one line
    #: per pronoun, who the German meant and who the Latvian named.
    who: list[dict] = field(default_factory=list)

    @property
    def blocking(self) -> list[Issue]:
        return [i for i in self.issues if i.blocking]


@dataclass
class Round:
    number: int
    text: str
    verdicts: list[Verdict] = field(default_factory=list)
    mechanical: list[str] = field(default_factory=list)

    @property
    def issues(self) -> list[Issue]:
        return [issue for verdict in self.verdicts for issue in verdict.issues]

    @property
    def blocking(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.blocking]

    @property
    def approved(self) -> bool:
        """Every judge approved and nothing mechanical objects.

        A round with no verdicts at all is not approved: it means the judges
        never ran, which is a failure to check rather than a clean bill.
        """
        return (
            bool(self.verdicts)
            and not self.mechanical
            and all(v.approved for v in self.verdicts)
            and not self.blocking
        )


@dataclass
class LoopResult:
    index: int
    source: str
    text: str
    rounds: list[Round] = field(default_factory=list)
    stopped: str = ""      # approved | rounds_exhausted | oscillating | draft_failed
    translation: TranslatedSegment | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.stopped == "approved"

    @property
    def needs_human(self) -> bool:
        return not self.approved

    @property
    def outstanding(self) -> list[Issue]:
        """What was still wrong with the text actually being kept."""
        for rnd in self.rounds:
            if rnd.text == self.text:
                return rnd.blocking + [i for i in rnd.issues if not i.blocking]
        return []

    def summary(self) -> str:
        rounds = len(self.rounds)
        if self.approved:
            return f"segment {self.index}: approved after {rounds} round(s)"
        return (
            f"segment {self.index}: {self.stopped.replace('_', ' ')} after "
            f"{rounds} round(s), {len(self.outstanding)} issue(s) for the human"
        )


# --- chunking --------------------------------------------------------------


def chunk_pair(source: str, target: str, max_words: int = 60) -> list[tuple[str, str]]:
    """Split a long paragraph into aligned German/Latvian pieces.

    Short paragraphs, which is most of them, come back whole. A long one is
    split on sentence boundaries in both languages and paired up.

    The pairing is only trusted when both sides yield the same number of
    sentences. German and Latvian do not always agree about that: a German
    sentence with a semicolon may come back as two, and a translator may join
    two short ones. Pairing anyway would hand the judge a German sentence
    beside an unrelated Latvian one, and every such pair reads as a
    catastrophic mistranslation. So an unequal split falls back to judging the
    paragraph whole, which is slower to read but never wrong.
    """
    if len(source.split()) <= max_words:
        return [(source, target)]

    left = [s for s in SENTENCE_SPLIT.split(source.strip()) if s.strip()]
    right = [s for s in SENTENCE_SPLIT.split(target.strip()) if s.strip()]
    if len(left) != len(right) or len(left) < 2:
        return [(source, target)]
    return list(zip(left, right))


# --- verdict parsing -------------------------------------------------------


FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(raw: str) -> dict | None:
    """Pull the JSON object out of a model reply.

    Deliberately not `strip_completion`: that cuts at a blank line, which is
    exactly where a pretty-printed JSON object has its contents.
    """
    if not raw or not raw.strip():
        return None
    text = raw.strip()

    fenced = FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_verdict(raw: str, stage: str, source: str) -> Verdict:
    """Turn a judge's reply into a verdict, discarding invented findings.

    An unparseable reply is *not* an approval. A judge that answered in prose,
    timed out, or returned nothing has not checked anything, and treating
    silence as consent is how an unchecked paragraph reaches the family.
    """
    verdict = Verdict(stage=stage, approved=False, raw=raw)
    parsed = extract_json(raw)
    if parsed is None:
        verdict.parse_failed = True
        verdict.issues.append(Issue(
            stage=stage, severity="blocking", source_span="", target_span="",
            problem="the checking model did not return a readable verdict",
        ))
        return verdict

    # Both judges are made to write a table before they judge, because both
    # were measured skipping a comparison they had the evidence for: stage 3
    # a pronoun, stage 2 a number. The tables differ only in what they list.
    for key, agree_key in (("who", "agrees"), ("facts", "same")):
        for entry in parsed.get(key) or []:
            if not isinstance(entry, dict):
                continue
            verdict.who.append({
                "de": str(entry.get("de", "")),
                "refers_to": str(entry.get("refers_to", "")),
                "lv": str(entry.get("lv", "")),
                "agrees": bool(entry.get(agree_key, True)),
            })

    normalized = " ".join(source.split()).lower()
    for entry in parsed.get("issues") or []:
        if not isinstance(entry, dict):
            continue
        span = str(entry.get("de") or entry.get("source") or "").strip()
        problem = str(entry.get("problem") or entry.get("issue") or "").strip()
        if not problem:
            continue

        # The quoted German must actually be in the paragraph. A judge that
        # cannot point at the text it objects to is describing a paragraph it
        # imagined, and acting on that sends a correct translation back for a
        # redo it cannot possibly satisfy.
        if span and " ".join(span.split()).lower() not in normalized:
            verdict.discarded += 1
            log.debug("%s judge quoted German not in the source: %r", stage, span)
            continue

        severity = str(entry.get("severity", "blocking")).strip().lower()
        verdict.issues.append(Issue(
            stage=stage,
            severity="minor" if severity.startswith("min") else "blocking",
            source_span=span,
            target_span=str(entry.get("lv") or entry.get("target") or "").strip(),
            problem=problem,
        ))

    # The verdict word and the issue list routinely contradict each other, and
    # the issue list wins. A judge that wrote "approve" and then listed a
    # blocking problem has not approved. A judge that wrote "redo" and then
    # listed nothing actionable, because it substantiated nothing or because
    # every quote it gave was invented, has asked for a redo it cannot specify:
    # honouring that costs a round and gives the translator no way to satisfy
    # it. So the round proceeds, and the unsubstantiated objection is recorded
    # as a minor issue rather than dropped, because the human should still see
    # that a judge was unhappy and could not say why.
    # A judge that wrote "agrees": false and then forgot to list the issue has
    # still found the error. The table is its own working, so it counts.
    quoted = {" ".join(i.source_span.split()).lower() for i in verdict.issues}
    for entry in verdict.who:
        if entry["agrees"] or " ".join(entry["de"].split()).lower() in quoted:
            continue
        verdict.issues.append(Issue(
            stage=stage, severity="blocking",
            source_span=entry["de"] if " ".join(entry["de"].split()).lower()
            in normalized else "",
            target_span=entry["lv"],
            problem=(
                f"{entry['de']!r} refers to {entry['refers_to']}, but the "
                f"Latvian renders it {entry['lv']!r}"
                if entry["refers_to"] else
                f"the German has {entry['de']!r} and the Latvian has "
                f"{entry['lv']!r}"
            ),
        ))

    claimed = str(parsed.get("verdict", "")).strip().lower()
    blocking = [i for i in verdict.issues if i.blocking]
    if claimed == "redo" and not blocking:
        verdict.issues.append(Issue(
            stage=stage, severity="minor", source_span="", target_span="",
            problem=(
                "the checking model asked for a redo without naming a problem"
                + (f" ({verdict.discarded} finding(s) quoted German that is not "
                   "in the paragraph)" if verdict.discarded else "")
            ),
        ))
    verdict.approved = not blocking
    return verdict


# --- stage 2: grammar and word-level fidelity ------------------------------


#: The register rule is the load-bearing sentence in both judge prompts.
#: This is the raw pass, and its flatness is the point: it exists so a family
#: member can lay it beside the German and check it phrase by phrase. A judge
#: not told this rewrites the memoir into good prose and calls every literal
#: rendering a defect, and the loop then spends three rounds destroying exactly
#: the property the pass exists to have.
REGISTER_RULE = (
    "This is the RAW pass, not a polished one. Flat, literal Latvian that "
    "follows the German phrase by phrase is CORRECT and must be approved. "
    "Never raise style, flow, elegance, word order that mirrors the German, or "
    "'this could read better' as an issue. Smoothing happens in a later pass "
    "over verified text."
)

MARKER_RULE = (
    "[?] and [??] mark places the manuscript could not be read. They are "
    "correct as they stand and must appear in the Latvian exactly as often as "
    "in the German. Never ask for one to be filled in."
)

VERDICT_FORMAT = (
    'Reply with JSON only, no prose around it:\n'
    '{"verdict": "approve" | "redo", "issues": [{"de": "<exact words copied '
    'from the German>", "lv": "<the Latvian you object to>", "severity": '
    '"blocking" | "minor", "problem": "<one sentence>"}]}\n'
    'Every issue MUST quote German copied verbatim from the text above; an '
    'issue whose quote is not found there is discarded. Use "blocking" only '
    'for a real error of meaning or grammar. If there is nothing wrong, reply '
    '{"verdict": "approve", "issues": []}'
)

#: Stage 2's equivalent of the pronoun table, and added for the same measured
#: reason. Asked in prose to check a paragraph, the judge read "20 Werst" and
#: "piecdesmit verstis" (fifty versts) on adjacent lines and approved it, three
#: times out of three. It is not that it cannot compare two numbers; it is that
#: nothing made it look. Made to copy every number out of the German and write
#: the Latvian beside it, it catches the change every time.
#:
#: Numbers are the worst possible thing to lose in a memoir. A wrong adjective
#: is a translation people argue about; a wrong distance, age or year is a
#: false fact about a family, and it reads exactly as confidently as a true one.
FACT_STEP = (
    'Before judging, fill in "facts". Copy out every number, quantity, '
    'distance, age, date, day, time and proper name in the GERMAN text, one '
    'entry each, and write beside it the exact Latvian words that render it '
    'and whether the two are the same. Latvian may spell a numeral out '
    '("20" as "divdesmit"): that is correct, and only a change of value is '
    'not. Every entry with "same": false is a blocking issue and must also '
    'appear in the issue list.'
)

GRAMMAR_SYSTEM = (
    "You check a German-to-Latvian translation of a 20th-century Baltic German "
    "family memoir, word by word.\n\n"
    "Report ONLY these:\n"
    "  - meaning in the German that is missing from the Latvian\n"
    "  - meaning in the Latvian that is not in the German\n"
    "  - a wrong word: mistranslated, or a modern or generic word where the "
    "German is specific\n"
    "  - a Latvian grammatical error: wrong case, wrong number, wrong verb "
    "form, wrong agreement\n"
    "  - a name, number, date or measurement that changed\n\n"
    f"{FACT_STEP}\n\n"
    f"{REGISTER_RULE}\n\n{MARKER_RULE}\n\n"
    'Reply with JSON only, no prose around it:\n'
    '{"facts": [{"de": "<the German number or name>", "lv": "<the Latvian '
    'words>", "same": true | false}], "verdict": "approve" | "redo", "issues": '
    '[{"de": "<exact words copied from the German>", "lv": "<the Latvian you '
    'object to>", "severity": "blocking" | "minor", "problem": "<one '
    'sentence>"}]}\n'
    'Every issue MUST quote German copied verbatim from the text above; an '
    'issue whose quote is not found there is discarded. Use "blocking" only '
    'for a real error of meaning or grammar. If there is nothing wrong, reply '
    'with "facts" filled in, "verdict": "approve" and an empty issue list.'
)


def verify_grammar(
    backend: Backend,
    source: str,
    target: str,
    gloss: Glossary | None = None,
    lang: str = "lv",
    max_words: int = 60,
) -> Verdict:
    """Stage 2. Judge each chunk on its own, then merge the findings."""
    gloss = gloss or glossary()
    merged = Verdict(stage=GRAMMAR, approved=True)

    for chunk_source, chunk_target in chunk_pair(source, target, max_words):
        notes = gloss.translation_notes(chunk_source, lang)
        user = f"German:\n{chunk_source}\n\nLatvian:\n{chunk_target}\n"
        if notes:
            # Without this the judge objects to the period vocabulary itself,
            # asking for 'pirts' to become 'sauna'. That is the one correction
            # the pipeline must never accept.
            user += (
                "\nThese renderings are fixed by the project glossary and are "
                "correct. Do not raise them as issues:\n" + "\n".join(notes) + "\n"
            )

        try:
            raw = backend.chat(GRAMMAR_SYSTEM, user, max_tokens=1200)
        except Exception as exc:
            log.warning("grammar judge failed: %s", exc)
            merged.approved = False
            merged.issues.append(Issue(
                stage=GRAMMAR, severity="blocking", source_span="", target_span="",
                problem=f"grammar check did not run: {type(exc).__name__}: {exc}",
            ))
            continue

        verdict = parse_verdict(raw, GRAMMAR, chunk_source)
        merged.issues.extend(verdict.issues)
        merged.discarded += verdict.discarded
        merged.who.extend(verdict.who)
        merged.parse_failed = merged.parse_failed or verdict.parse_failed
        merged.raw = (merged.raw + "\n" + verdict.raw).strip()
        merged.approved = merged.approved and verdict.approved

    return merged


# --- stage 3: context and story accuracy -----------------------------------


#: Stage 3 does its work in the reply, before it judges anything.
#:
#: Measured, and the reason this field exists. A paragraph opening "In der Zeit
#: ihrer Abwesenheit wurden sie vertreten" was translated with "sie" resolved
#: to the farmhands instead of the two gentlemen who drove to town in the
#: previous paragraph. Both judges approved it. The German pronoun has no
#: antecedent inside the paragraph, so stage 2 cannot see the error at all, and
#: stage 3 had the context in front of it and did not think to look. Made to
#: write the antecedents down first, it catches it.
ANTECEDENT_STEP = (
    'Before judging, fill in "who". List every pronoun and every reference to a '
    'person or group in the GERMAN target paragraph (sie, er, ihrer, ihn, '
    'dieser, die beiden, and so on). For each one write three things: who it '
    'refers to, resolved using the context paragraphs; the exact Latvian words '
    'that render it; and whether those two agree. Do not skip a pronoun because '
    'its answer seems obvious, and do not write "agrees": true without having '
    'read the Latvian words you just quoted.\n'
    'Every entry with "agrees": false is a blocking issue and must also appear '
    'in the issue list. Wherever the Latvian names a person, group, place or '
    'time where the German has only a pronoun or an article, that name is a '
    'claim the translator added: it agrees only if the context supports it.'
)

CONTEXT_SYSTEM = (
    "You check whether a Latvian translation tells the same story as the "
    "German original, in a 20th-century Baltic German family memoir.\n\n"
    "You are given the surrounding paragraphs for context. Judge ONLY the "
    "target paragraph. Report ONLY these:\n"
    "  - who did what to whom has changed: a different person acting, a "
    "relationship or role swapped\n"
    "  - when or where has changed, or an event has moved in the sequence\n"
    "  - the Latvian contradicts the surrounding paragraphs where the German "
    "does not\n"
    "  - a pronoun resolved to the wrong person, or a pronoun replaced by a "
    "name the German does not give\n"
    "  - a statement turned into its opposite, or a hedge turned into a "
    "certainty\n"
    "  - something asserted that the German does not assert\n\n"
    f"{ANTECEDENT_STEP}\n\n"
    f"{REGISTER_RULE}\n\n{MARKER_RULE}\n\n"
    "The surrounding paragraphs are context only. Never raise an issue about "
    "them, and never ask the target paragraph to repeat or explain them.\n\n"
    'Reply with JSON only, no prose around it:\n'
    '{"who": [{"de": "<the German pronoun or reference>", "refers_to": "<who, '
    'from the context>", "lv": "<the exact Latvian words rendering it>", '
    '"agrees": true | false}], "verdict": "approve" | "redo", "issues": '
    '[{"de": "<exact words copied from the German>", "lv": "<the Latvian you '
    'object to>", "severity": "blocking" | "minor", "problem": "<one '
    'sentence>"}]}\n'
    'Every issue MUST quote German copied verbatim from the target paragraph; '
    'an issue whose quote is not found there is discarded. Use "blocking" only '
    'for a real change to the story. If the story is unchanged, reply with '
    '"who" filled in, "verdict": "approve" and an empty issue list.'
)


def verify_context(
    backend: Backend, segment: Segment, target: str, gloss: Glossary | None = None,
    lang: str = "lv",
) -> Verdict:
    """Stage 3. The whole paragraph, with its neighbours fenced off."""
    gloss = gloss or glossary()
    parts: list[str] = []
    if segment.before or segment.after:
        # Fenced, and before the task, for the same reason the translation
        # prompt fences it: loose context gets mistaken for the job.
        parts.append(
            "----- CONTEXT, German, for understanding only -----\n"
            + " ".join(x for x in (segment.before, segment.after) if x)
            + "\n----- END OF CONTEXT -----"
        )
    parts.append(
        "Now judge THIS paragraph and only this one.\n\n"
        f"German:\n{segment.source}\n\nLatvian:\n{target}"
    )

    try:
        raw = backend.chat(CONTEXT_SYSTEM, "\n\n".join(parts), max_tokens=1200)
    except Exception as exc:
        log.warning("context judge failed: %s", exc)
        return Verdict(
            stage=CONTEXT, approved=False,
            issues=[Issue(
                stage=CONTEXT, severity="blocking", source_span="", target_span="",
                problem=f"context check did not run: {type(exc).__name__}: {exc}",
            )],
        )
    return parse_verdict(raw, CONTEXT, segment.source)


# --- mechanical gate -------------------------------------------------------


def mechanical_problems(
    source: str, target: str, gloss: Glossary, lang: str = "lv"
) -> list[str]:
    """The checks that are not opinions, and that no judge can vote past."""
    problems: list[str] = []
    validation = validate_latvian(source, target)
    if not validation.ok:
        problems.extend(validation.warnings)

    missing = gloss.missing_terms(source, target, lang)
    if missing:
        problems.append("period terms dropped: " + ", ".join(missing))

    if count_markers(target) < count_markers(source):
        problems.append("an illegible marker was filled in")
    return problems


# --- the redo --------------------------------------------------------------


REDO_SYSTEM = (
    "Tulko no vācu valodas latviski. Iepriekšējais tulkojums tika noraidīts. "
    "Izlabo nosauktās kļūdas un atstāj pārējo tuvu vācu tekstam. Izvadi tikai "
    "jauno tulkojumu latviešu valodā, bez komentāriem un bez 'LV:' priekšvārda."
)


def redo(
    backend: Backend,
    segment: Segment,
    rejected: str,
    issues: list[Issue],
    gloss: Glossary,
    exemplars: list[tuple[str, str]] | None = None,
    lang: str = "lv",
) -> str:
    """Translate the paragraph again, with the findings as constraints.

    A redo that does not carry the findings is the same call as the draft, and
    at temperature zero it returns the same text: the loop then runs its full
    round count and changes nothing. So the rejected text and every finding go
    into the prompt, and the model is told not to reproduce them.
    """
    findings = "\n".join(f"- {issue.line()}" for issue in issues) or "- unspecified"
    user = "\n\n".join([
        build_prompt(segment, gloss, exemplars, lang).rsplit("\nLV:", 1)[0],
        "----- NORAIDĪTAIS TULKOJUMS -----\n" + rejected + "\n----- BEIGAS -----",
        "Konstatētās kļūdas, kuras jāizlabo:\n" + findings,
        "Uzraksti tulkojumu no jauna:\nLV:",
    ])
    try:
        return strip_completion(backend.chat(REDO_SYSTEM, user, max_tokens=1500))
    except Exception as exc:
        log.warning("redo failed: %s", exc)
        return ""


# --- the loop --------------------------------------------------------------


def run_loop(
    segment: Segment,
    draft_backend: Backend,
    judge_backend: Backend | None = None,
    context_backend: Backend | None = None,
    gloss: Glossary | None = None,
    exemplars: list[tuple[str, str]] | None = None,
    cfg: dict | None = None,
) -> LoopResult:
    """Draft, judge, redo, until both judges approve or the loop gives up.

    `judge_backend` runs stage 2 and `context_backend` stage 3. They may be the
    same model; they are separate arguments so they need not be, and pointing
    stage 3 at a different family is the cheapest available improvement in
    independence.
    """
    gloss = gloss or glossary()
    cfg = cfg if cfg is not None else project().get("translate", {})
    verify_cfg = cfg.get("verify", {}) or {}
    lang = cfg.get("target", "lv")
    max_rounds = max(1, int(verify_cfg.get("max_rounds", 3)))
    chunk_words = int(verify_cfg.get("chunk_words", 60))

    result = LoopResult(index=segment.index, source=segment.source, text="")

    # Round one drafts and runs the mechanical checks, and deliberately stops
    # there: `translate_segment` is called with no check backend, so its
    # critique, revision and back-translation passes do not run.
    #
    # They are not skipped to save money. Critique and revise are stage 2 done
    # worse: one prose opinion, no severity, no quote to verify against, and
    # applied blind. Running both means the paragraph is edited by an unchecked
    # critic before the checked ones ever see it, and stage 2 then judges text
    # nothing traced. Back-translation goes with them because it was measured
    # uninformative on this material: a faithful round trip diverges 29-67%,
    # which overlaps what a wrong translation scores, so it separates nothing.
    # Without the loop, `make translate --no-verify` still runs all five.
    drafted = translate_segment(
        segment, draft_backend, None, gloss, exemplars, cfg
    )
    result.translation = drafted
    if not drafted.text:
        result.stopped = "draft_failed"
        result.warnings.extend(drafted.warnings)
        return result

    text = drafted.text
    seen: set[str] = set()
    best: Round | None = None

    for number in range(1, max_rounds + 1):
        rnd = Round(number=number, text=text)
        rnd.mechanical = mechanical_problems(segment.source, text, gloss, lang)

        # The judges are asked only about text that already passed the
        # mechanical gate. Spending two model calls to be told a paragraph is
        # fine, when the glossary has already proved it is not, teaches the
        # loop nothing and costs a round.
        if not rnd.mechanical:
            if judge_backend is not None:
                rnd.verdicts.append(verify_grammar(
                    judge_backend, segment.source, text, gloss, lang, chunk_words
                ))
            judge3 = context_backend or judge_backend
            if judge3 is not None:
                rnd.verdicts.append(verify_context(judge3, segment, text, gloss, lang))

        result.rounds.append(rnd)
        if best is None or _better(rnd, best):
            best = rnd

        if rnd.approved:
            result.text = text
            result.stopped = "approved"
            return result

        if number == max_rounds:
            break

        seen.add(_key(text))
        findings = rnd.blocking or rnd.issues
        if rnd.mechanical:
            findings = findings + [Issue(
                stage="mechanical", severity="blocking", source_span="",
                target_span="", problem=problem,
            ) for problem in rnd.mechanical]

        candidate = redo(
            judge_backend or draft_backend, segment, text, findings,
            gloss, exemplars, lang,
        )
        if not candidate:
            result.warnings.append(f"round {number}: the redo produced nothing")
            break
        if _key(candidate) in seen:
            # The judges are pulling in opposite directions, or the model has
            # nothing else to offer. Either way another round produces the same
            # argument at the same price.
            result.warnings.append(
                f"round {number}: the redo returned a text already rejected; "
                "the loop is not converging"
            )
            result.text = best.text
            result.stopped = "oscillating"
            return result
        text = candidate

    # Out of rounds. Keep the best text seen, not the last one: a late redo can
    # be worse than what it replaced, and there is no reason to prefer it.
    assert best is not None
    result.text = best.text
    result.stopped = result.stopped or "rounds_exhausted"
    return result


def _key(text: str) -> str:
    return " ".join(text.split()).lower()


def _better(candidate: Round, incumbent: Round) -> bool:
    """Fewer mechanical problems first, then fewer blocking issues, then fewer.

    Mechanical problems outrank everything because they are facts rather than
    judgements: a paragraph that dropped a protected term is worse than one a
    judge merely dislikes.
    """
    return (
        len(candidate.mechanical), len(candidate.blocking), len(candidate.issues)
    ) < (
        len(incumbent.mechanical), len(incumbent.blocking), len(incumbent.issues)
    )
