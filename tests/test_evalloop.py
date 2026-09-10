"""Stage 8b: the three-stage loop.

Every test here drives scripted judges rather than a model, because what is
being tested is the loop's behaviour when a judge misbehaves: invents a
finding, answers in prose, contradicts itself, or disagrees forever with the
other judge. Those are the cases that decide whether the loop improves the
translation or quietly ruins it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.config import glossary  # noqa: E402
from historylator.evalloop import (  # noqa: E402
    CONTEXT, GRAMMAR, CONTEXT_SYSTEM, GRAMMAR_SYSTEM, Issue, chunk_pair,
    extract_json, mechanical_problems, parse_verdict, redo, run_loop,
    verify_context, verify_grammar,
)
from historylator.translate import Segment  # noqa: E402

GERMAN = (
    "Nach der Badstube gab es sofort das Abendessen. Ausser zwei Dejouranten "
    "gingen alsdann fast alle Knechte weg zu ihren Angehörigen in den Dörfern."
)
GOOD = (
    "Pēc pirts uzreiz bija vakariņas. Bez diviem dežurantiem tad gandrīz visi "
    "kalpi aizgāja pie saviem piederīgajiem ciemos."
)
#: Same meaning, different wording, and still passes every mechanical check.
#: Used wherever a redo has to produce something genuinely different.
ALTERNATIVE = (
    "Pēc pirts tūlīt pat bija vakariņas. Izņemot divus dežurantus, gandrīz "
    "visi kalpi tad devās pie saviem piederīgajiem ciemos."
)

APPROVE = json.dumps({"verdict": "approve", "issues": []})


def reject(de: str, problem: str = "meaning dropped", severity: str = "blocking") -> str:
    return json.dumps({
        "verdict": "redo",
        "issues": [{"de": de, "lv": "…", "severity": severity, "problem": problem}],
    })


class Judge:
    """A scripted judge. Records what it was asked, returns queued replies."""

    def __init__(self, replies: list[str], drafts: list[str] | None = None) -> None:
        self.replies = list(replies)
        self.drafts = list(drafts or [])
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append((system, user))
        # A redo is a translation request, not a verdict, and comes from the
        # draft queue so a test can script the two independently.
        if "Izlabo nosauktās kļūdas" in system:
            return self.drafts.pop(0) if self.drafts else ""
        return self.replies.pop(0) if self.replies else APPROVE

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        return self.drafts.pop(0) if self.drafts else GOOD


class Drafter:
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        return self.texts.pop(0) if self.texts else GOOD

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        return "OK"


def segment() -> Segment:
    return Segment(0, GERMAN)


CFG = {"target": "lv", "verify": {"enabled": True, "max_rounds": 3}}


# --- reading a judge's reply ----------------------------------------------


def test_json_survives_fences_and_chatter() -> None:
    assert extract_json('```json\n{"verdict": "approve"}\n```') == {"verdict": "approve"}
    assert extract_json('Here you go:\n{"verdict": "redo"}\nHope that helps.') == {
        "verdict": "redo"}
    assert extract_json("no json at all") is None
    assert extract_json("") is None


def test_pretty_printed_json_is_not_cut_at_the_blank_line() -> None:
    """`strip_completion` would truncate here, which is why it is not used.

    It cuts at the first blank line, and a formatted JSON object with a blank
    line in it would come back as an unparseable fragment. The verdict would
    then read as a parse failure and force a pointless redo on a paragraph the
    judge had actually approved.
    """
    raw = '{\n  "verdict": "approve",\n\n  "issues": []\n}'
    assert extract_json(raw) == {"verdict": "approve", "issues": []}


def test_prose_instead_of_a_verdict_is_not_an_approval() -> None:
    """Silence must never read as consent; nothing was checked."""
    verdict = parse_verdict("Looks fine to me!", GRAMMAR, GERMAN)
    assert not verdict.approved
    assert verdict.parse_failed
    assert verdict.blocking


def test_an_empty_reply_is_not_an_approval() -> None:
    assert not parse_verdict("", GRAMMAR, GERMAN).approved


def test_an_issue_quoting_german_that_is_not_there_is_discarded() -> None:
    """The main defence against a judge that invents work.

    A finding must point at the text it objects to. One that cannot is about a
    paragraph the judge imagined, and acting on it sends a correct translation
    back for a redo that cannot possibly satisfy it.
    """
    verdict = parse_verdict(reject("Die Pferde standen im Stall"), GRAMMAR, GERMAN)
    assert verdict.discarded == 1
    assert verdict.blocking == [], "an invented finding forced a redo"
    assert verdict.approved


def test_a_quote_that_is_really_there_is_kept() -> None:
    verdict = parse_verdict(reject("Ausser zwei Dejouranten"), GRAMMAR, GERMAN)
    assert len(verdict.issues) == 1
    assert not verdict.approved


def test_quote_matching_ignores_whitespace_differences() -> None:
    """A model re-wrapping a quote is not a model inventing one."""
    verdict = parse_verdict(reject("Ausser   zwei\nDejouranten"), GRAMMAR, GERMAN)
    assert len(verdict.issues) == 1


def test_a_minor_issue_does_not_force_a_redo() -> None:
    """Judges under-approve. Without a severity floor the loop never settles."""
    verdict = parse_verdict(
        reject("das Abendessen", "could be phrased better", severity="minor"),
        GRAMMAR, GERMAN,
    )
    assert verdict.approved
    assert verdict.issues and not verdict.blocking


def test_a_blocking_issue_overrules_an_approve_verdict() -> None:
    said_approve = json.dumps({
        "verdict": "approve",
        "issues": [{"de": "das Abendessen", "lv": "x", "severity": "blocking",
                    "problem": "wrong meal"}],
    })
    assert not parse_verdict(said_approve, GRAMMAR, GERMAN).approved


def test_a_redo_with_nothing_to_act_on_proceeds_but_is_recorded() -> None:
    """A redo the translator cannot possibly satisfy is not worth a round.

    It is also not worth hiding: the judge was unhappy, so the objection is
    carried to the human as a minor issue instead of being dropped.
    """
    verdict = parse_verdict(json.dumps({"verdict": "redo", "issues": []}),
                            GRAMMAR, GERMAN)
    assert verdict.approved
    assert verdict.issues and not verdict.blocking
    assert "without naming a problem" in verdict.issues[0].problem


def test_an_all_invented_rejection_says_so_in_the_recorded_note() -> None:
    verdict = parse_verdict(reject("Die Pferde standen im Stall"), GRAMMAR, GERMAN)
    assert verdict.approved
    assert "not in the paragraph" in verdict.issues[0].problem


# --- chunking --------------------------------------------------------------


def test_a_short_paragraph_is_judged_whole() -> None:
    assert chunk_pair(GERMAN, GOOD) == [(GERMAN, GOOD)]


def test_a_long_paragraph_splits_on_sentences() -> None:
    source = " ".join([f"Das ist der Satz Nummer {i} in diesem langen Absatz." for i in range(8)])
    target = " ".join([f"Šis ir teikums numurs {i} šajā garajā rindkopā." for i in range(8)])
    chunks = chunk_pair(source, target, max_words=20)
    assert len(chunks) == 8
    assert chunks[3][0].startswith("Das ist der Satz Nummer 3")
    assert chunks[3][1].startswith("Šis ir teikums numurs 3")


def test_an_unequal_split_falls_back_to_the_whole_paragraph() -> None:
    """Pairing mismatched sentences is worse than not pairing at all.

    German and Latvian do not always agree on sentence count. Zipping them
    anyway puts an unrelated Latvian sentence beside each German one, and every
    single pair then reads as a catastrophic mistranslation.
    """
    source = " ".join([f"Satz Nummer {i} steht hier geschrieben." for i in range(8)])
    target = " ".join([f"Teikums numurs {i} ir šeit." for i in range(5)])
    assert chunk_pair(source, target, max_words=20) == [(source, target)]


# --- the mechanical gate ---------------------------------------------------


def test_a_clean_translation_has_no_mechanical_problems() -> None:
    assert mechanical_problems(GERMAN, GOOD, glossary()) == []


def test_a_dropped_period_term_is_mechanical_not_a_matter_of_opinion() -> None:
    paraphrased = GOOD.replace("kalpi", "strādnieki").replace("pirts", "saunas")
    problems = mechanical_problems(GERMAN, paraphrased, glossary())
    assert any("period terms dropped" in p for p in problems)


def test_a_filled_in_illegible_marker_is_caught_mechanically() -> None:
    problems = mechanical_problems("Nach der [?] gab es Abendessen",
                                   "Pēc pirts bija vakariņas", glossary())
    assert any("marker" in p or "uncertainty" in p for p in problems)


# --- the judges themselves -------------------------------------------------


def test_both_judges_are_told_the_raw_pass_must_stay_literal() -> None:
    """The single most likely way this loop destroys the work it checks.

    The raw pass is deliberately flat so a family member can lay it beside the
    German phrase by phrase. A judge not told that treats every literal
    rendering as a defect, and three rounds of redo then smooth away exactly
    the property the pass exists to have.
    """
    for prompt in (GRAMMAR_SYSTEM, CONTEXT_SYSTEM):
        assert "RAW pass" in prompt
        assert "Never raise style" in prompt


def test_both_judges_are_told_not_to_fill_in_illegible_markers() -> None:
    for prompt in (GRAMMAR_SYSTEM, CONTEXT_SYSTEM):
        assert "[?]" in prompt
        assert "filled in" in prompt


def test_the_grammar_judge_is_handed_the_glossary_as_settled() -> None:
    """Otherwise it objects to 'pirts' and asks for 'sauna'.

    That is the one correction the pipeline must never accept, and a judge with
    no glossary makes it confidently, every time.
    """
    judge = Judge([APPROVE])
    verify_grammar(judge, GERMAN, GOOD, glossary())
    _, user = judge.calls[0]
    assert "pirts" in user
    assert "Do not raise them as issues" in user


def test_the_context_judge_fences_the_neighbours_off() -> None:
    """Loose context gets judged instead of the target; the drafting prompt
    learned this the expensive way and the judge prompt inherits the fix."""
    judge = Judge([APPROVE])
    seg = Segment(0, GERMAN, before="Der Werktag war früh beendet.",
                  after="Die Mägde sangen.")
    verify_context(judge, seg, GOOD, glossary())
    _, user = judge.calls[0]
    assert "END OF CONTEXT" in user
    assert user.index("END OF CONTEXT") < user.index(GERMAN)


def test_a_judge_that_raises_is_a_blocking_issue_not_an_approval() -> None:
    class Broken:
        def chat(self, system, user, max_tokens):
            raise RuntimeError("429 rate limited")

    verdict = verify_grammar(Broken(), GERMAN, GOOD, glossary())
    assert not verdict.approved
    assert "429" in verdict.issues[0].problem

    verdict = verify_context(Broken(), segment(), GOOD, glossary())
    assert not verdict.approved
    assert verdict.stage == CONTEXT


# --- the redo --------------------------------------------------------------


def test_the_redo_carries_the_rejected_text_and_the_findings() -> None:
    """Without both, the redo is the draft call again.

    Temperature is zero, so the same prompt returns the same text and the loop
    spends its whole budget converging on nothing.
    """
    judge = Judge([], drafts=[ALTERNATIVE])
    issues = [Issue(GRAMMAR, "blocking", "das Abendessen", "brokastis",
                    "Abendessen is supper, not breakfast")]
    out = redo(judge, segment(), GOOD, issues, glossary())

    assert out == ALTERNATIVE
    _, user = judge.calls[0]
    assert GOOD in user, "the rejected text was not shown to the model"
    assert "Abendessen is supper" in user, "the finding was not passed on"
    assert GERMAN in user, "the German source was not passed on"


def test_a_failing_redo_returns_nothing_rather_than_raising() -> None:
    class Broken:
        def chat(self, system, user, max_tokens):
            raise RuntimeError("model unavailable")

    assert redo(Broken(), segment(), GOOD, [], glossary()) == ""


# --- the loop --------------------------------------------------------------


def test_a_clean_paragraph_is_approved_in_one_round() -> None:
    judge = Judge([APPROVE, APPROVE, APPROVE, APPROVE])
    result = run_loop(segment(), Drafter([GOOD]), judge, cfg=CFG)

    assert result.approved
    assert result.stopped == "approved"
    assert result.text == GOOD
    assert len(result.rounds) == 1
    assert result.outstanding == []


def test_a_rejection_forces_a_redo_and_the_second_round_can_pass() -> None:
    judge = Judge(
        replies=[
            reject("Ausser zwei Dejouranten"),       # round 1, grammar
            APPROVE,                                 # round 1, context
            APPROVE, APPROVE,                        # round 2, both
        ],
        drafts=[ALTERNATIVE],
    )
    result = run_loop(segment(), Drafter([GOOD]), judge, cfg=CFG)

    assert result.approved
    assert result.text == ALTERNATIVE
    assert len(result.rounds) == 2


def test_stage_three_alone_can_force_a_redo() -> None:
    """Grammar-perfect and still about the wrong people."""
    judge = Judge(
        replies=[APPROVE,                                  # grammar is happy
                 reject("fast alle Knechte", "the maids, not the farmhands"),
                 APPROVE, APPROVE],
        drafts=[ALTERNATIVE],
    )
    result = run_loop(segment(), Drafter([GOOD]), judge, cfg=CFG)

    assert result.approved
    assert result.text == ALTERNATIVE
    assert any(i.stage == CONTEXT for i in result.rounds[0].issues)


def test_a_mechanical_failure_is_not_put_to_the_judges() -> None:
    """The glossary is a fact. Asking two models to vote on it wastes a round
    and invites them to overrule it."""
    dropped = GOOD.replace("kalpi", "strādnieki")
    judge = Judge([APPROVE, APPROVE, APPROVE, APPROVE], drafts=[ALTERNATIVE])
    result = run_loop(segment(), Drafter([dropped]), judge, cfg=CFG)

    first = result.rounds[0]
    assert first.mechanical, "the dropped term was not caught"
    assert first.verdicts == [], "the judges were called on text already known bad"
    assert not first.approved


def test_judges_approving_cannot_override_a_mechanical_failure() -> None:
    dropped = GOOD.replace("pirts", "saunas")
    judge = Judge([APPROVE] * 8, drafts=[dropped, dropped])
    result = run_loop(segment(), Drafter([dropped]), judge,
                      cfg={"target": "lv", "verify": {"max_rounds": 2}})
    assert not result.approved


def test_the_loop_stops_when_a_redo_repeats_a_rejected_text() -> None:
    """Two judges pulling in opposite directions is a real failure mode.

    Stage 2 asks for one word, stage 3 asks for another, and the translation
    flips between them until the budget runs out. Noticing the repeat ends it
    at the point the argument became visible, rather than three rounds later.
    """
    judge = Judge(
        replies=[reject("das Abendessen")] * 10,
        drafts=[GOOD, GOOD, GOOD],
    )
    result = run_loop(segment(), Drafter([GOOD]), judge,
                      cfg={"target": "lv", "verify": {"max_rounds": 5}})

    assert result.stopped == "oscillating"
    assert result.needs_human
    assert len(result.rounds) < 5
    assert any("not converging" in w for w in result.warnings)


def test_running_out_of_rounds_hands_the_paragraph_to_a_human() -> None:
    """It does not quietly accept round three."""
    judge = Judge(
        replies=[reject("das Abendessen")] * 10,
        drafts=[ALTERNATIVE, GOOD + " Vēl viens teikums."],
    )
    result = run_loop(segment(), Drafter([GOOD]), judge,
                      cfg={"target": "lv", "verify": {"max_rounds": 3}})

    assert result.stopped == "rounds_exhausted"
    assert result.needs_human
    assert result.text, "a paragraph must still come out, flagged rather than lost"
    assert result.outstanding


def test_the_best_round_is_kept_not_the_last() -> None:
    """A late redo can be worse than what it replaced.

    Round two here drops a protected term, which is a fact rather than a
    judgement, so round one's text is the one that survives.
    """
    worse = GOOD.replace("kalpi", "strādnieki")
    judge = Judge(
        replies=[reject("das Abendessen"), APPROVE,   # round 1: one judge objects
                 APPROVE, APPROVE],                   # round 2 never reaches them
        drafts=[worse],
    )
    result = run_loop(segment(), Drafter([GOOD]), judge,
                      cfg={"target": "lv", "verify": {"max_rounds": 2}})

    assert result.text == GOOD
    assert result.rounds[1].mechanical


def test_a_failed_draft_never_reaches_the_judges() -> None:
    class Broken:
        def complete(self, prompt, stops, max_tokens):
            raise RuntimeError("CUDA out of memory")

        def chat(self, system, user, max_tokens):
            return "OK"

    judge = Judge([APPROVE])
    result = run_loop(segment(), Broken(), judge, cfg=CFG)

    assert result.stopped == "draft_failed"
    assert result.needs_human
    assert judge.calls == []


def test_no_judges_configured_is_never_an_approval() -> None:
    """A misconfigured profile must not silently mean 'everything passes'."""
    result = run_loop(segment(), Drafter([GOOD]), None, cfg=CFG)
    assert not result.approved
    assert result.text == GOOD, "the draft is still returned, just unapproved"


def test_a_redo_that_produces_nothing_stops_the_loop() -> None:
    judge = Judge(replies=[reject("das Abendessen"), APPROVE], drafts=[])
    result = run_loop(segment(), Drafter([GOOD]), judge, cfg=CFG)

    assert not result.approved
    assert any("produced nothing" in w for w in result.warnings)
    assert result.text == GOOD


def test_the_summary_says_what_happened() -> None:
    judge = Judge([APPROVE] * 6)
    result = run_loop(segment(), Drafter([GOOD]), judge, cfg=CFG)
    assert "approved after 1 round" in result.summary()


# --- the tables the judges fill in before judging --------------------------
#
# Both judges were measured skipping a comparison they had the evidence for:
# stage 3 read a German pronoun and an unrelated Latvian noun and approved,
# stage 2 read "20 Werst" and "piecdesmit verstis" and approved, three times
# out of three. Neither was unable to compare; nothing made either look. Made
# to copy the German out and write the Latvian beside it, both catch it.


def test_stage_three_must_resolve_pronouns_against_the_context() -> None:
    from historylator.evalloop import ANTECEDENT_STEP

    assert "who" in CONTEXT_SYSTEM
    assert "refers_to" in CONTEXT_SYSTEM
    assert "resolved using the context" in ANTECEDENT_STEP


def test_stage_two_must_copy_out_every_number_and_name() -> None:
    from historylator.evalloop import FACT_STEP

    assert "facts" in GRAMMAR_SYSTEM
    assert "number" in FACT_STEP and "date" in FACT_STEP


def test_spelling_a_numeral_out_is_not_a_changed_number() -> None:
    """Latvian writes '20' as 'divdesmit'. Told nothing, the judge reports
    every numeral in the book as altered and the loop never terminates."""
    from historylator.evalloop import FACT_STEP

    assert "divdesmit" in FACT_STEP
    assert "only a change of value" in FACT_STEP


def test_a_disagreement_in_the_table_blocks_even_if_the_judge_forgot_it() -> None:
    """The table is the judge's own working, so it counts as a finding.

    A judge that writes '"agrees": false' and then files no issue has still
    found the error. Reading only the issue list would throw it away.
    """
    raw = json.dumps({
        "who": [{"de": "ihrer", "refers_to": "die beiden Herrn",
                 "lv": "Kalpu", "agrees": False}],
        "verdict": "approve",
        "issues": [],
    })
    verdict = parse_verdict(raw, CONTEXT, "In der Zeit ihrer Abwesenheit")
    assert not verdict.approved
    assert verdict.blocking
    assert "die beiden Herrn" in verdict.blocking[0].problem


def test_the_fact_table_blocks_the_same_way() -> None:
    raw = json.dumps({
        "facts": [{"de": "20 Werst", "lv": "piecdesmit verstis", "same": False}],
        "verdict": "approve", "issues": [],
    })
    verdict = parse_verdict(raw, GRAMMAR, "welche 20 Werst von uns lag")
    assert not verdict.approved
    assert "piecdesmit verstis" in verdict.blocking[0].problem


def test_a_table_row_already_filed_as_an_issue_is_not_duplicated() -> None:
    raw = json.dumps({
        "facts": [{"de": "20 Werst", "lv": "piecdesmit", "same": False}],
        "verdict": "redo",
        "issues": [{"de": "20 Werst", "lv": "piecdesmit", "severity": "blocking",
                    "problem": "distance changed"}],
    })
    verdict = parse_verdict(raw, GRAMMAR, "welche 20 Werst von uns lag")
    assert len(verdict.blocking) == 1


def test_an_agreeing_table_does_not_manufacture_issues() -> None:
    raw = json.dumps({
        "who": [{"de": "sie", "refers_to": "die beiden Herrn", "lv": "viņi",
                 "agrees": True}],
        "verdict": "approve", "issues": [],
    })
    verdict = parse_verdict(raw, CONTEXT, "wurden sie vertreten")
    assert verdict.approved
    assert verdict.issues == []


def test_the_table_is_carried_into_the_report() -> None:
    """It is the most readable evidence in the whole record: one line per
    pronoun saying who the German meant and who the Latvian named."""
    raw = json.dumps({
        "who": [{"de": "sie", "refers_to": "die beiden Herrn", "lv": "viņi",
                 "agrees": True}],
        "verdict": "approve", "issues": [],
    })
    assert parse_verdict(raw, CONTEXT, "wurden sie vertreten").who == [
        {"de": "sie", "refers_to": "die beiden Herrn", "lv": "viņi", "agrees": True}
    ]
