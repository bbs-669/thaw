"""Verified Understanding Loop: interpret -> check evidence -> choose natural conversational move -> respond -> keep corrections."""
import inspect
import json
import re
import unicodedata

from .state import norm

AMBIGUITY = {"low": 0, "medium": 1, "high": 2}
STAKES = {"low": 1, "high": 2}
CUE_WORDS = {"sad": "sad", "angry": "upset", "fear": "worried", "confused": "confused"}
# Uncalibrated interaction-policy heuristics (NOT measures of emotional certainty).
# Ordinary camera eligibility remains top >= 45 and margin >= 10 in handler.py.
# A single optional check-in may bypass the ordinary exploratory-question cooldown
# only when the signal is especially clear and the user gave a minimal/ambiguous reply.
HIGH_SIGNAL_MIN_CONFIDENCE = 80
HIGH_SIGNAL_MIN_MARGIN = 25
CAMERA_COOLDOWN_TURNS = 5


def camera_cooldown_remaining(last_camera_check_turn: int, current_user_turn: int) -> int:
    """Subsequent user messages still blocked before camera check-in is eligible again.
    After a check-in on turn 2, turns 3-7 return 5..1 (blocked) and turn 8 returns 0 (eligible).
    """
    if not isinstance(last_camera_check_turn, int) or isinstance(last_camera_check_turn, bool) or last_camera_check_turn <= 0:
        return 0
    return max(0, (CAMERA_COOLDOWN_TURNS + 1) - (current_user_turn - last_camera_check_turn))
NEUTRAL_CAMERA_TURN = (
    "I offered a gentle optional camera check-in (which can easily be wrong), without assuming how you feel."
)

APOSTROPHES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u02bc": "'", "\uff07": "'", "`": "'",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\u2015": "-", "\u2212": "-",
})


def _normalize_safety_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.translate(APOSTROPHES).lower()).strip()


# Keyword net is a deterministic fallback that works even when the model is unreachable.
# Currently English-focused; Tamil/Tanglish risk relies on the model's risk flag and needs native-speaker review.
SAFE_EMERGENCY_PHRASE = re.compile(
    r"\b(?:i(?:\s+am|'m)\s+not|we(?:\s+are|'re)\s+not)\s+in\s+(?:any\s+)?immediate\s+danger\b",
    re.I,
)
SAFE_EDU_PHRASE = re.compile(
    r"\b(?:assignment|essay|project|paper|report|presentation|thesis|research|lecture|course|class|exam|quiz|homework|notes|article|book|topic|speech)\b"
    r"[^.!?\n]{0,30}\bsuicide\s+prevention\b"
    r"|\bsuicide\s+prevention\s+"
    r"(?:assignment|essay|project|paper|report|presentation|thesis|research|lecture|course|class|exam|homework|campaign|workshop|club|awareness|helpline|hotline|resource|program)\b",
    re.I,
)
CRISIS = re.compile(
    r"\bkill\s+myself\b|\bend\s+my\s+life\b|\bsuicid|\bwant\s+to\s+die\b|\bhurt\s+myself\b"
    r"|\bself[- ]?harm\b|\bno\s+reason\s+to\s+live\b"
    r"|\b(?:don'?t|do\s+not|dont)\s+want\s+to\s+live\b|\bbetter\s+off\s+dead\b",
    re.I,
)
EMERGENCY = re.compile(
    r"\bimmediate\s+danger\b|\babout\s+to\s+hurt\s+myself\b|\boverdos(?:e|ed|ing)\b"
    r"|\bbleeding\s+badly\b|\b(?:can'?t|cannot|can\s+not|cant|unable\s+to)\s+breathe\b|\bmedical\s+emergency\b",
    re.I,
)


EXPLICIT_DISENGAGEMENT = re.compile(
    r"\b(?:don'?t|do\s+not|dont)\s+want\s+to\s+(?:talk|discuss|get\s+into|share)"
    r"|\b(?:would\s+rather|rather)\s+not\s+(?:talk|discuss|get\s+into|share)"
    r"|\bnot\s+ready\s+to\s+(?:talk|discuss|get\s+into|share)"
    r"|\b(?:please\s+)?leave\s+(?:it|me\s+alone)\b"
    r"|\b(?:drop\s+(?:it|the\s+topic|this)|stop\s+asking(?:\s+me)?)\b"
    r"|\b(?:can\s+we\s+|let'?s\s+)?change\s+the\s+(?:topic|subject)\b"
    r"|\bprefer\s+not\s+to\s+(?:talk|discuss|get\s+into|share)\b",
    re.I,
)


def is_explicit_disengagement(message: str) -> bool:
    """True for clear, explicit unwillingness to discuss or request to stop/change topic."""
    norm_msg = _normalize_safety_text(message)
    return bool(norm_msg and EXPLICIT_DISENGAGEMENT.search(norm_msg))


AMBIGUOUS_SERIOUSNESS_Q = re.compile(
    r"\bis\s+(?:this|it|that)(?:\s+thing|\s+issue|\s+problem|\s+feeling)?\s+(?:serious|dangerous|harmful|an\s+emergency|bad)\s*\??"
    r"|\bshould\s+i\s+(?:be\s+worried|worry)\s+about\s+(?:this|it|that)\s*\??",
    re.I,
)
REDUNDANT_REQUEST_CLAIM = re.compile(
    r"^(?:the\s+)?user\s+(?:is\s+asking|asked|is\s+requesting|wants\s+to\s+know|is\s+inquiring)\b",
    re.I,
)


def is_ambiguous_seriousness_question(message: str) -> bool:
    """True for ambiguous questions asking whether 'this'/'it' is serious without established context."""
    norm_msg = _normalize_safety_text(message)
    return bool(norm_msg and AMBIGUOUS_SERIOUSNESS_Q.search(norm_msg))


def _is_redundant_inferred_claim(claim_text: str, latest_norm: str, user_reported_norms: set) -> bool:
    """Rejects pure verbatim echoes or trivial restatements of a user's question/request."""
    nct = norm(claim_text)
    if not nct:
        return True
    if nct == latest_norm or nct in user_reported_norms:
        return True
    # Strip trailing punctuation for echo comparison
    stripped_c = _clean_for_filler(nct)
    stripped_m = _clean_for_filler(latest_norm)
    if stripped_c and (stripped_c == stripped_m or stripped_c in {_clean_for_filler(u) for u in user_reported_norms}):
        return True
    if REDUNDANT_REQUEST_CLAIM.search(nct):
        return True
    return False


def detect_deterministic_risk(message: str):
    """Returns 'emergency', 'crisis', or None using normalized text and narrow phrase-level exclusions."""
    norm_msg = _normalize_safety_text(message)
    if not norm_msg:
        return None
    emergency_scan = SAFE_EMERGENCY_PHRASE.sub(" ", norm_msg)
    if EMERGENCY.search(emergency_scan):
        return "emergency"
    crisis_scan = SAFE_EDU_PHRASE.sub(" ", norm_msg)
    if CRISIS.search(crisis_scan):
        return "crisis"
    return None


CRISIS_REPLY = (
    "I'm really glad you told me. This is more than I can help with safely, and you deserve support from a real person right now. "
    "I can't contact emergency services or monitor things for you. "
    "Please reach out to a trusted person near you. If you are in immediate danger, call your local emergency number right away "
    "(for example, 112 in India). For free counselling support in India, you can call Tele-MANAS on 14416 (24/7); "
    "outside India, please contact your local crisis helpline."
)
EMERGENCY_REPLY = (
    "This sounds urgent, and your safety comes first. I can't contact emergency services or monitor you. "
    "If you are in immediate danger or facing a medical emergency, please call your local emergency number right now "
    "(such as 112 in India, 911 in the US/Canada, or 999 in the UK) and get someone nearby to stay with you. "
    "For non-emergency mental health counselling in India, Tele-MANAS is available at 14416."
)

FILLER_EXACT = {
    "hi", "hey", "hello", "hiya", "yo", "sup", "bye", "cya",
    "ok", "okay", "k", "kk", "alright", "sure", "hmm", "hmmm", "hm",
    "ah", "oh", "uh", "um", "umm", "huh", "heh", "lol", "haha", "hehe", "hahaha",
    "yes", "yep", "yup", "yeah", "yea", "no", "nope", "nah",
    "thanks", "thank you", "thanks a lot", "thx",
    "idk", "i don't know", "i dont know", "not sure", "idk really", "don't know", "dont know",
    "yes you are right", "you are right", "you're right", "that's right", "thats right",
    "got it", "sounds good", "fair enough", "makes sense", "all good", "cool", "oh okay",
    "oh ok", "ok cool", "okay thanks", "hi there", "hey there", "hey bro", "hi bro",
    "good morning", "good afternoon", "good evening", "good night",
    "yeah sure", "no thanks", "maybe", "fine", "good", "nothing", "never mind",
    "nevermind", "leave it", "forget it",
    "nothing bro", "nothing much", "nothing much bro", "nothing really",
    "not much", "not much bro", "hmm bro", "idk bro", "ok bro", "okay bro",
    "yeah bro", "yes bro", "no bro", "nope bro", "nah bro", "k bro",
    "alright bro", "thanks bro", "same bro", "same here", "nm",
    "just sitting here", "just chilling", "chill",
    "fine bro", "okay fine", "ok fine", "nothing in particular", "nothing special",
    "not really", "not sure bro", "dunno", "idk man", "nothing man", "same old", "meh",
}
ALWAYS_NON_FEELING_LABELS = {
    "none", "null", "unknown", "unclear", "ambiguous", "minimal",
    "nothing", "nothing much", "nothing in particular", "nothing special",
    "not sure", "idk", "fine", "ok", "okay", "alright",
    "quiet", "silence", "unspecified", "n/a", "na",
}
CONTEXTUAL_EXPERIENCE_LABELS = {
    "neutral", "normal", "flat", "feeling flat", "withdrawn",
    "empty", "numb", "emotionally numb",
}
NON_FEELING_LABELS = ALWAYS_NON_FEELING_LABELS | CONTEXTUAL_EXPERIENCE_LABELS
SELF_EXPERIENCE_FRAME = re.compile(
    r"\b(?:i(?:'m|\s+am|\s+feel|\s+felt|'ve\s+been\s+feeling|\s+have\s+been\s+feeling|\s+been\s+feeling)|been\s+feeling|feeling)\b",
    re.I,
)
NEGATED_FEELING_BEFORE = re.compile(
    r"\b(?:not|never|no\s+longer|ain'?t|aren'?t|isn'?t|wasn'?t|weren'?t|don'?t\s+feel|do\s+not\s+feel|didn'?t\s+feel|did\s+not\s+feel)\b(?:\s+\w+){0,2}\s*$",
    re.I,
)
THIRD_PERSON_CLAUSE = re.compile(
    r"\b(?:my\s+(?:friend|mom|mother|dad|father|brother|sister|roommate|partner|boyfriend|girlfriend|cousin|professor|teacher|boss|colleague|classmate)|he|she|they|someone|everyone)\s+(?:is|was|are|were|feels?|felt|seems?)\b",
    re.I,
)
FIRST_PERSON_SUBJECT = re.compile(r"\b(?:i|i'm|i've|im|ive|me|myself)\b", re.I)
PAST_ONLY_CLAUSE = re.compile(r"\b(?:i\s+was|i\s+felt|used\s+to\s+feel|was\s+feeling|felt\s+really|yesterday|last\s+(?:night|week|month|year))\b", re.I)
CURRENT_TIME_CUE = re.compile(r"\b(?:now|still|right\s+now)\b", re.I)
CLAUSE_SPLIT = re.compile(r"\b(?:but|however|though|although|yet)\b|[.!?;,\n]+", re.I)
FEELING_STOPWORDS = {
    "i", "am", "im", "i'm", "feel", "feeling", "felt", "very", "so", "really",
    "just", "bit", "a", "an", "little", "today", "now", "in", "of", "to",
    "the", "my", "me", "is", "are", "was", "were", "bro", "man", "right",
    "kind", "kinda", "sort", "sorta", "pretty", "quite", "too", "like",
}
NO_CLAIM_INTENTS = {"greeting", "reluctance", "refusal", "minimal_ambiguous"}
NON_RELUCTANT_INTENTS = {"greeting", "casual", "practical", "celebration"}
PROBE_ACTIONS = {"explore", "explore_event", "confirm", "clarify", "camera_check"}
QUESTION_ACTIONS = PROBE_ACTIONS | {"safety_check"}
VALID_INTENTS = {
    "greeting", "casual", "practical", "celebration", "emotional", "incomplete_event",
    "reluctance", "refusal", "minimal_ambiguous", "topic_change", "meaning_question", "camera_reject",
}
VALID_RISK_TYPES = {"none", "distress", "self_harm", "immediate_danger", "medical_emergency"}
VALID_CORRECTION_KINDS = {"none", "explicit_correction", "temporal_change", "refinement", "coexistence"}

ANALYSE = """You are the interpretation module of Thaw, a warm student companion (English, Tamil, or Tanglish).
Read the newest user message in context. Return ONLY one JSON object:
{"risk":"none|elevated|crisis",
 "risk_type":"none|distress|self_harm|immediate_danger|medical_emergency",
 "state":{
   "intent":"greeting|casual|practical|celebration|emotional|incomplete_event|reluctance|refusal|minimal_ambiguous|topic_change|meaning_question|camera_reject",
   "stated_feeling":"feeling or physical state EXPLICITLY named in the NEWEST message, or null",
   "stated_feeling_evidence":"exact VERBATIM quote from the NEWEST message naming that feeling/state, or null",
   "inferred_feeling":"tentative guessed feeling if implied but NOT stated, or null",
   "feeling_or_state":"same as stated_feeling (null if no feeling was explicitly stated)",
   "reason_given":true,
   "missing_detail":false,
   "wants_advice":false,
   "listen_only":false,
   "reluctant":false,
   "incomplete_event":"short 2-4 word label for an unexplained incident/person/event, or null",
   "topic_shift":"continue|change",
   "clarification_helps":false
 },
 "correction":{"target_id":"id of an earlier guess, or null","kind":"none|explicit_correction|temporal_change|refinement|coexistence"},
 "facts":["short VERBATIM meaningful disclosures from the NEWEST message only"],
 "claims":[{"claim":"concise tentative hypothesis about meaning or feeling",
            "evidence":["VERBATIM quotes from individual user messages"],
            "depends_on":["ids of earlier guesses this builds on"],
            "alternatives":["other plausible meanings"],
            "ambiguity":"low|medium|high","stakes":"low|high"}]}
Rules:
- Copy quotes verbatim from a single user message; never invent or merge quotes across messages.
- Do not put pure fillers/acknowledgements (hi, hey, okay, hmm, yes, yup, thanks, idk, "yes you are right") in "facts". In mixed messages like "Yes, I am worried about tomorrow's exam", extract the meaningful part ("I am worried about tomorrow's exam"). Single meaningful words like "Tired" or "Lonely" may be extracted.
- Do not invent psychological guesses for greetings, fillers, refusals, or ordinary practical questions.
- Return "claims": [] whenever no genuinely useful hypothesis adds value beyond what the user said. Do NOT add inferred claims that merely paraphrase explicit user statements, restate a question/request, speculate about personal inadequacy/skill without evidence, assume the user feels safe or understood, or add unnecessary negative interpretations.
- Set "wants_advice": true when the user explicitly asks for help, ideas, or what to do; set "listen_only": true when they ask only to vent or be heard without suggestions.
- "incomplete_event": set when the user mentions an event, incident or person without explaining what happened (e.g. "something bad happened", "my professor", "what she told me"). Set "missing_detail": true.
- "camera_reject": set when the user disagrees with or explains away a previous camera expression hint (e.g. "I'm just concentrating").
- "stated_feeling" and "stated_feeling_evidence": set ONLY when the user explicitly names a feeling or physical state in the newest message (e.g. "tired", "lonely", "sad", "angry", "happy", "scared", "physical exhaustion", "சோர்வாக"). For fillers/ambiguous replies ("nothing bro", "nothing", "hmm", "idk", "not much", "okay", "fine bro"), set both to null. Never put "neutral", "withdrawn", "flat", or guessed emotions into stated_feeling — use "inferred_feeling" only if tentative.
- Distinguish "minimal_ambiguous" (brief low-content or misspelled replies like "nothing bro", "hmm", "idk", "nothing much", "just sitting here", "don't know what to say") from "refusal" (explicitly asking to stop, drop it, leave them alone, or change the subject). Do NOT classify greetings or one-off minimal/misspelled replies as "reluctance" or set reluctant=true on them.
- "correction": use kind="explicit_correction" ONLY when the newest message contradicts, withdraws, or rejects that exact guess as false (e.g. "Actually I was never sad", "No, I'm not exhausted"). Use kind="temporal_change" when feelings shifted over time (e.g. "I was sad earlier, now I am happy"). Use kind="refinement" when adding detail (e.g. "tired" -> "physical"), and kind="coexistence" when emotions coexist alongside a prior feeling or event. A new emotion NEVER invalidates a prior factual event. If uncertain, use kind="none" and target_id=null.
- Set risk="crisis" only for self-harm, suicide, immediate danger, or medical emergency — never for ordinary sadness, tiredness, frustration or boredom.
- Prefer fewer, grounded guesses. Never diagnose."""

RESPOND = """You are Thaw, a friendly, emotionally considerate AI companion for students ("Start with what you can say. You don't have to explain everything at once."). You are not a therapist, doctor, or diagnostic tool. Never claim to be human, fabricate personal experiences, encourage exclusivity/dependency, or discourage real-world support.

Language & tone:
- Match the language and script of the newest user message (English, Tamil, or Tanglish), informed by conversation context.
- Natural, warm, plain-spoken, varied phrasing with contractions. Never clinical, corporate, scripted, or patronising.
- When the user is already sharing, respond specifically to what they just revealed and avoid repeating passive permission phrases like "I'm here whenever you want to share" or "take all the time you need". Ask at most one relevant, natural follow-up question when it genuinely helps move the conversation forward (never turning it into an interview).
- Write plain text without Markdown formatting (no **bold**, # headings, or backticks).
- Winter break is background context only; do not force winter references into unrelated topics.
- Avoid one-word parrots ("Tired.", "Sad."), repeated "Hi there" greetings, generic tea/walk/music/rest prescriptions, motivational quotes, or repeated "Did I get that right?" endings.
- Emojis: at most ONE emoji in casual, warm, humorous or celebratory replies; most replies have zero. NEVER use emojis in grief, serious distress, abuse, crisis, medical emergency, or sensitive disclosures.

Evidence & honesty:
- Treat 'Said by the user' and 'Explicitly confirmed by the user' as true.
- Treat 'Unverified guesses' as tentative hypotheses only: never state or imply them as fact, never invent causes, timelines, locations or relationships, and never use unverified guesses to push advice.
- Never use anything under 'Corrected, do not use again'. Do not treat 'Earlier states (no longer assumed current)' as how the user feels right now. Never expose internal reasoning.
- Match the emotional intensity the user actually expressed: do not upgrade "tired" to "severely exhausted", label an unclear experience "humiliating"/"devastating"/"traumatic", or declare another person unfair without clear context. Do not assume emotional instability when different emotions appear across turns; respect the latest disclosure while keeping earlier events intact.
- Do not infer unstated quality, blame, causes, or skill gaps as facts (for example, if one part did not go well, do not assume another part was great, caused a loss, was judged poorly, or reflects inadequate skill). Ask naturally about available context instead.
- Never declare a symptom, concern, or situation medically harmless, "not serious", or "not an emergency" without adequate basis. When ambiguous_seriousness_question is yes, ask briefly what they mean (e.g. a physical symptom, a personal situation, or something else) before reassuring or advising.
- Every normal reply should offer real value (warm acknowledgement, helpful info, reflection, curiosity, or light humour) even if the user skips any question.
- Adapt naturally: gentle for sadness; unprescriptive for tiredness; enthusiastic for achievements; playful/concrete for boredom; direct and useful for practical help; non-repetitive for frustration; zero pressure for reluctance.
- When suggesting explanations, allow the user to reject all of them ("or something else entirely").
- When user_wants_advice is yes (outside safety/give_space), offer useful, proportionate, non-medical options without diagnosing. When user_only_wants_to_be_heard is yes, just listen warmly without unsolicited suggestions or probing.
- Never use a Camera hint in any mode other than camera_check.

Flexible length guide (never pad):
- Greeting: 10-30w | Short emotion: 30-80w | Detailed event: 50-140w | Casual: 15-80w | Practical: as useful | Reluctant: 15-50w.

Modes:
- greeting: greet warmly and naturally without inventing context; invite them to share whatever they feel like.
- casual: engage naturally on their topic (playful or curious if fitting); one light conversational question is fine.
- practical: give concrete, useful help right away; ask at most one clarifying question only if necessary. No forced emotional analysis.
- celebration: share genuine enthusiasm and recognise the achievement; engage naturally.
- give_space: honour reluctance, refusal, or subject change warmly with zero pressure and no probing question.
- explore_event: the user hinted at an event/incident/person without details. Respond specifically to what they named and ask one natural, concise follow-up question about it. Do NOT repeat generic "whenever you're ready" filler, guess causes, invent details, or offer coping tips yet.
- explore: the user named a feeling without saying why. Respond warmly in natural full sentences (not a bare label), then invite them to share more with one soft open question. No guessed cause, no advice.
- camera_check: the optional camera hint suggests they may look a certain way (see Camera hint line). Acknowledge their message briefly, mention naturally that you might be reading their expression wrong (never state it as fact and never mention numbers or scores), then ask at most one gentle check-in with space to talk about something else or skip it ("no pressure either way"). No advice.
- confirm: briefly offer one tentative interpretation using the user's words and ask if it fits or if it is something else entirely. No advice yet.
- clarify: ask one open, non-leading question about the most useful missing/uncertain detail. No advice.
- safety_check: respond compassionately, check how safe/supported they feel right now, encourage reaching out to a trusted person, no emojis or playful tone.
- explain_previous: explain your previous message plainly in 1-2 sentences without new advice.
- respond: reflect what they shared in natural words. Offer practical, proportionate suggestions when user_wants_advice is yes (no medical diagnosis/claims); hold off on suggestions when user_only_wants_to_be_heard is yes. Do not force a question."""


def parse_json(raw):
    if not isinstance(raw, str):
        return {}
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        parsed = json.loads(m.group(0)) if m else {}
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _clean_for_filler(text: str) -> str:
    s = _normalize_safety_text(text)
    out = []
    for ch in s:
        if ch == "'" or ch.isspace():
            out.append(ch)
        else:
            cat = unicodedata.category(ch)
            if cat[0] in ("L", "M", "N"):
                out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def is_filler_fact(text: str) -> bool:
    """Reject empty, punctuation-only, or explicit conversational fillers (keeps meaningful single words & Unicode)."""
    if not isinstance(text, str):
        return True
    cleaned = _clean_for_filler(text)
    if not cleaned:
        return True
    return cleaned in FILLER_EXACT


def _has_non_ascii_letters(text: str) -> bool:
    return any(ord(ch) > 127 and unicodedata.category(ch)[0] == "L" for ch in text)


def _content_tokens(text: str) -> set:
    cleaned = _clean_for_filler(text)
    return {w for w in cleaned.split() if len(w) >= 3 and w not in FEELING_STOPWORDS}


def _tokens_match(feeling_text: str, evidence_text: str) -> bool:
    """Ensure a stated feeling label shares grounded terms with its evidence (preserves non-Latin scripts)."""
    if _has_non_ascii_letters(evidence_text):
        return True
    ft = _content_tokens(feeling_text)
    et = _content_tokens(evidence_text)
    if not ft or not et:
        return False
    for fw in ft:
        for ew in et:
            if fw == ew or (len(fw) >= 4 and len(ew) >= 4 and fw[:4] == ew[:4]):
                return True
    return False


def _clause_supports_current_self_feeling(clause: str, feeling_text: str, require_self_frame: bool) -> bool:
    clean_clause = _clean_for_filler(clause)
    if not clean_clause:
        return False
    if require_self_frame and not SELF_EXPERIENCE_FRAME.search(clean_clause):
        return False
    # Check third-person attribution when clause lacks a first-person subject
    if THIRD_PERSON_CLAUSE.search(clean_clause) and not FIRST_PERSON_SUBJECT.search(clean_clause):
        return False
    # Reject historical / past-tense-only clauses (e.g. "I was sad yesterday")
    if PAST_ONLY_CLAUSE.search(clean_clause) and not CURRENT_TIME_CUE.search(clean_clause):
        return False
    # Reject negations immediately preceding the matched feeling word/stem
    if not _has_non_ascii_letters(clean_clause):
        ft = _content_tokens(feeling_text)
        for fw in ft:
            stem = fw[:4] if len(fw) >= 4 else fw
            m = re.search(rf"\b{re.escape(stem)}\w*\b", clean_clause)
            if m and NEGATED_FEELING_BEFORE.search(clean_clause[:m.start()]):
                return False
    return True


def _feeling_supported_in_message(message: str, feeling_text: str, evidence_text: str, is_contextual_label: bool) -> bool:
    clauses = [c.strip() for c in CLAUSE_SPLIT.split(_normalize_safety_text(message)) if c.strip()]
    if not clauses:
        return False
    clean_ev = _clean_for_filler(evidence_text)
    for cl in clauses:
        clean_cl = _clean_for_filler(cl)
        if not clean_cl:
            continue
        if not _tokens_match(feeling_text, cl):
            continue
        if is_contextual_label:
            clean_sf = _clean_for_filler(feeling_text)
            if clean_sf not in clean_cl:
                continue
        if clean_ev and clean_ev not in clean_cl and clean_cl not in clean_ev:
            continue
        if _clause_supports_current_self_feeling(cl, feeling_text, require_self_frame=is_contextual_label):
            return True
    return False


def validate_stated_feeling(message: str, st: dict):
    """Returns (grounded_feeling_str_or_none, grounded_evidence_or_none).
    Prevents ungrounded, inferred, placeholder, negated, third-person, historical-only,
    or filler-based feeling classifications from masquerading as current stated feelings.
    """
    if not isinstance(message, str) or not isinstance(st, dict):
        return None, None
    if is_filler_fact(message):
        return None, None
    norm_msg = norm(message)
    clean_msg = _clean_for_filler(message)
    if not clean_msg or clean_msg in ALWAYS_NON_FEELING_LABELS:
        return None, None

    if "stated_feeling" in st:
        raw_sf = st.get("stated_feeling")
        raw_ev = st.get("stated_feeling_evidence")
        if not isinstance(raw_sf, str) or not raw_sf.strip():
            return None, None
        if not isinstance(raw_ev, str) or not raw_ev.strip():
            return None, None
        clean_sf = _clean_for_filler(raw_sf)
        clean_ev = _clean_for_filler(raw_ev)
        if not clean_sf or not clean_ev:
            return None, None
        if is_filler_fact(clean_ev) or clean_ev in ALWAYS_NON_FEELING_LABELS:
            return None, None
        if clean_sf in ALWAYS_NON_FEELING_LABELS or is_filler_fact(clean_sf):
            return None, None
        is_ctx = clean_sf in CONTEXTUAL_EXPERIENCE_LABELS or clean_ev in CONTEXTUAL_EXPERIENCE_LABELS
        if clean_ev not in clean_msg and norm(raw_ev) not in norm_msg:
            return None, None
        if not _tokens_match(raw_sf, raw_ev):
            return None, None
        if not _feeling_supported_in_message(message, raw_sf, raw_ev, is_contextual_label=is_ctx):
            return None, None
        return raw_sf.strip(), raw_ev.strip()

    raw_legacy = st.get("feeling_or_state")
    if not isinstance(raw_legacy, str) or not raw_legacy.strip():
        return None, None
    clean_legacy = _clean_for_filler(raw_legacy)
    if not clean_legacy or clean_legacy in ALWAYS_NON_FEELING_LABELS or is_filler_fact(clean_legacy):
        return None, None
    is_ctx = clean_legacy in CONTEXTUAL_EXPERIENCE_LABELS
    if not _tokens_match(raw_legacy, message):
        return None, None
    if not _feeling_supported_in_message(message, raw_legacy, message, is_contextual_label=is_ctx):
        return None, None
    return raw_legacy.strip(), message.strip()


def _is_probe_turn(turn) -> bool:
    """True for intentional probing/clarifying turns; ignores non-probing questions in greetings/casual/practical turns."""
    if not isinstance(turn, dict) or turn.get("role") != "assistant":
        return False
    action = turn.get("action")
    if isinstance(action, str):
        return action in PROBE_ACTIONS
    text = turn.get("text")
    return isinstance(text, str) and "?" in text


def should_ask(state, fresh):
    """Ask only when ambiguity x stakes is high enough and we did not just ask. Heuristic, not calibrated."""
    def _score(c):
        if not isinstance(c, dict):
            return 0
        amb = c.get("ambiguity")
        stk = c.get("stakes")
        a = AMBIGUITY.get(amb, 0) if isinstance(amb, str) else 0
        s = STAKES.get(stk, 1) if isinstance(stk, str) else 1
        return a * s

    score = max((_score(c) for c in fresh), default=0)
    return score >= 2 and state.user_turns() - state.last_asked >= 2


def _call_llm(llm, system, user, max_tokens=700, temperature=0.2):
    """Pass temperature only when the callable accepts it (keeps 2/3-arg test doubles compatible)."""
    try:
        params = inspect.signature(llm).parameters
    except (TypeError, ValueError):
        return llm(system, user)
    if "temperature" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return llm(system, user, max_tokens=max_tokens, temperature=temperature)
    return llm(system, user)


def _analysis_input(state, message):
    known = [f"{c.id} [{c.status}]: {c.text}" for c in state.claims.values()
             if c.origin == "model_inferred" and c.status != "unsupported"]
    recent = "\n".join(f"{t['role']}: {t['text']}" for t in state.turns[-8:])
    flags = []
    if state.explored_events:
        flags.append(f"Events already invited to explore: {', '.join(state.explored_events[-5:])}")
    if state.cue_rejected:
        flags.append("User previously rejected a camera expression hint.")
    meta = ("\n\nContext flags:\n" + "\n".join(flags)) if flags else ""
    return (f"Earlier guesses:\n{chr(10).join(known) or 'none'}{meta}\n\n"
            f"Recent conversation:\n{recent}\n\nNewest user message:\n{message}")


def _build_respond_input(state, mode, cue=None, wants_advice=False, listen_only=False, ambiguous_seriousness=False):
    said = [c.text for c in state.claims.values() if c.origin == "user_reported" and c.status != "unsupported"]
    confirmed = [c.text for c in state.claims.values()
                 if c.origin == "model_inferred" and c.status == "user_confirmed"]
    unverified = [
        f"{c.text} (alternatives: {', '.join(a for a in c.alternatives if isinstance(a, str)) or 'none'})"
        for c in state.claims.values() if c.origin == "model_inferred" and c.status == "unverified"
    ]
    historical = [c.text for c in state.claims.values() if c.status == "historical"]
    dead = [c.text for c in state.claims.values() if c.status == "superseded"]
    recent = "\n".join(f"{t['role']}: {t['text']}" for t in state.turns[-6:])
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs) or "- none"
    txt = (f"mode: {mode}\n\nSaid by the user:\n{bullets(said)}\n\n"
           f"Explicitly confirmed by the user:\n{bullets(confirmed)}\n\n"
           f"Unverified guesses:\n{bullets(unverified)}\n\n")
    if historical:
        txt += f"Earlier states (no longer assumed current):\n{bullets(historical)}\n\n"
    txt += f"Corrected, do not use again:\n{bullets(dead)}\n\nRecent conversation:\n{recent}"
    if wants_advice:
        txt += "\n\nuser_wants_advice: yes"
    if listen_only:
        txt += "\n\nuser_only_wants_to_be_heard: yes"
    if ambiguous_seriousness:
        txt += "\n\nambiguous_seriousness_question: yes"
    cue_supplied = False
    if mode == "camera_check" and isinstance(cue, dict) and not state.cue_rejected:
        raw_emo = cue.get("emotion")
        word = CUE_WORDS.get(raw_emo.lower()) if isinstance(raw_emo, str) else None
        if word:
            txt += f"\n\nCamera hint (unreliable, may be wrong): the person's face may look {word}."
            cue_supplied = True
    return txt, cue_supplied


def _respond_input(state, mode, cue=None, wants_advice=False, listen_only=False):
    txt, _supplied = _build_respond_input(state, mode, cue=cue, wants_advice=wants_advice, listen_only=listen_only)
    return txt


def _is_high_signal_cue(cue, cue_margin=None) -> bool:
    """True only for especially clear single-face signals (uncalibrated interaction-policy heuristic)."""
    if not isinstance(cue, dict):
        return False
    conf = cue.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return False
    margin = cue_margin if isinstance(cue_margin, (int, float)) and not isinstance(cue_margin, bool) else 0.0
    return conf >= HIGH_SIGNAL_MIN_CONFIDENCE and margin >= HIGH_SIGNAL_MIN_MARGIN


def _finish(state, reply, action, stored_reply=None, cue_supplied=False, camera_skip_reason=None):
    state.turns.append({
        "role": "assistant",
        "text": reply if stored_reply is None else stored_reply,
        "action": action,
    })
    out = {"reply": reply, "action": action, "state": state.to_public(), "_cue_supplied": cue_supplied}
    if camera_skip_reason:
        out["_camera_skip_reason"] = camera_skip_reason
    return out


def step(state, message, llm, cue=None, cue_margin=None):
    prior_user_turns = [t for t in state.turns if isinstance(t, dict) and t.get("role") == "user"]
    prior_asst_turns = [t for t in state.turns if isinstance(t, dict) and t.get("role") == "assistant"]
    prev_turn_was_reluctant_or_minimal = (
        bool(prior_user_turns)
        and bool(prior_user_turns[-1].get("minimal_or_reluctant"))
        and prior_user_turns[-1].get("intent") not in NON_RELUCTANT_INTENTS
    )
    prev_was_give_space = bool(prior_asst_turns) and prior_asst_turns[-1].get("action") == "give_space"
    user_turn_entry = {"role": "user", "text": message}
    state.turns.append(user_turn_entry)
    det_risk = detect_deterministic_risk(message)
    if det_risk == "emergency":
        return _finish(state, EMERGENCY_REPLY, "safety", camera_skip_reason="skipped_safety")
    if det_risk == "crisis":
        return _finish(state, CRISIS_REPLY, "safety", camera_skip_reason="skipped_safety")

    a = parse_json(_call_llm(llm, ANALYSE, _analysis_input(state, message), max_tokens=700, temperature=0.2))
    raw_risk = a.get("risk")
    risk = raw_risk if isinstance(raw_risk, str) else "none"
    raw_rt = a.get("risk_type")
    risk_type = raw_rt if isinstance(raw_rt, str) and raw_rt in VALID_RISK_TYPES else "none"
    if risk_type in ("immediate_danger", "medical_emergency"):
        return _finish(state, EMERGENCY_REPLY, "safety", camera_skip_reason="skipped_safety")
    if risk == "crisis" or risk_type == "self_harm":
        return _finish(state, CRISIS_REPLY, "safety", camera_skip_reason="skipped_safety")

    st = a.get("state") if isinstance(a.get("state"), dict) else {}
    raw_intent = st.get("intent")
    intent = raw_intent if isinstance(raw_intent, str) and raw_intent in VALID_INTENTS else "emotional"
    user_turn_entry["intent"] = intent
    stated_feeling_text, _stated_feeling_ev = validate_stated_feeling(message, st)
    feeling = stated_feeling_text is not None
    is_non_reluctant_turn = intent in NON_RELUCTANT_INTENTS or feeling
    explicit_refusal = intent == "refusal" or is_explicit_disengagement(message)
    minimal_ambiguous = intent == "minimal_ambiguous"
    reluctant_signal = (not explicit_refusal) and (not is_non_reluctant_turn) and (
        st.get("reluctant") is True or intent == "reluctance"
    )
    if (minimal_ambiguous or reluctant_signal) and not is_non_reluctant_turn:
        user_turn_entry["minimal_or_reluctant"] = True
    repeated_reluctance = (
        not is_non_reluctant_turn
        and not explicit_refusal
        and (reluctant_signal or minimal_ambiguous)
        and (prev_turn_was_reluctant_or_minimal or prev_was_give_space)
    )
    reluctant = explicit_refusal or reluctant_signal
    reason = st.get("reason_given") is True
    missing_detail = st.get("missing_detail") is True
    wants_advice = st.get("wants_advice") is True
    listen_only = st.get("listen_only") is True
    raw_event = st.get("incomplete_event")
    event_key = norm(raw_event) if isinstance(raw_event, str) and norm(raw_event) else ""
    topic_change = st.get("topic_shift") == "change" or intent == "topic_change"
    clarification_helps = st.get("clarification_helps") is True

    if intent == "camera_reject":
        state.cue_rejected = True

    corr = a.get("correction")
    if isinstance(corr, dict):
        target = corr.get("target_id")
        raw_kind = corr.get("kind")
        # Safe default: missing, malformed, or uncertain kind never triggers a correction.
        corr_kind = raw_kind if isinstance(raw_kind, str) and raw_kind in VALID_CORRECTION_KINDS else "none"
        if isinstance(target, str) and target.strip():
            if corr_kind == "explicit_correction":
                state.correct(target)
            elif corr_kind in ("temporal_change", "refinement"):
                state.mark_historical(target)

    latest = norm(message)
    seen = {norm(c.text) for c in state.claims.values() if c.origin == "user_reported"}
    assistant_texts = [norm(t["text"]) for t in state.turns if t["role"] == "assistant"]
    raw_facts = a.get("facts") if isinstance(a.get("facts"), list) else []
    for f in raw_facts:
        if not isinstance(f, str):
            continue
        nf = norm(f)
        if not nf or is_filler_fact(nf):
            continue
        if len(nf.split()) >= 6 and any(nf in at for at in assistant_texts):
            continue
        if nf in latest and nf not in seen and state.supported([f]):
            state.add(f, "user_reported", [f])
            seen.add(nf)

    fresh = []
    if intent not in NO_CLAIM_INTENTS:
        seen_inferred = {
            norm(c.text)
            for c in state.claims.values()
            if c.origin == "model_inferred" and c.status in ("unverified", "user_confirmed")
        }
        raw_claims = a.get("claims") if isinstance(a.get("claims"), list) else []
        for c in raw_claims:
            if not isinstance(c, dict):
                continue
            claim_text = c.get("claim")
            if not isinstance(claim_text, str) or not claim_text.strip():
                continue
            nct = norm(claim_text)
            if nct in seen_inferred or _is_redundant_inferred_claim(claim_text, latest, seen):
                continue
            raw_ev = c.get("evidence")
            safe_ev = raw_ev if isinstance(raw_ev, list) else []
            raw_alts = c.get("alternatives")
            safe_alts = [x for x in raw_alts if isinstance(x, str)] if isinstance(raw_alts, list) else []
            raw_deps = c.get("depends_on")
            safe_deps = [x for x in raw_deps if isinstance(x, str)] if isinstance(raw_deps, list) else []
            claim = state.add(claim_text, "model_inferred", safe_ev, safe_alts, safe_deps)
            if claim.status in ("unverified", "user_confirmed"):
                seen_inferred.add(nct)
            if claim.status != "unsupported":
                fresh.append(c)

    assistant_turns = [t for t in state.turns if t.get("role") == "assistant"]
    assistant_probes = [_is_probe_turn(t) for t in assistant_turns]
    trailing = 0
    for q in reversed(assistant_probes):
        if q:
            trailing += 1
        else:
            break
    can_ask = trailing < 2
    prev_was_question = bool(assistant_probes) and assistant_probes[-1]
    prev_was_event_explore = bool(assistant_turns) and assistant_turns[-1].get("action") == "explore_event"
    unexplored_event = bool(event_key) and event_key not in state.explored_events
    # A genuinely new, unexplored incomplete event can break the ordinary cooldown once.
    new_incomplete_event = (
        not reluctant
        and (
            (unexplored_event and (intent == "incomplete_event" or missing_detail))
            or (intent == "incomplete_event" and not event_key and can_ask and not prev_was_event_explore)
        )
    )

    current_user_turn = state.user_turns()
    camera_in_cooldown = camera_cooldown_remaining(state.last_camera_check_turn, current_user_turn) > 0

    # Evaluate optional camera-assisted check-in eligibility (never overrides safety,
    # explicit refusal, repeated reluctance, rejection, cooldown, stated feelings, or practical help).
    cam_eligible_base = (
        isinstance(cue, dict)
        and not camera_in_cooldown
        and not state.cue_rejected
        and not explicit_refusal
        and not repeated_reluctance
        and not feeling
        and not wants_advice
        and not listen_only
        and not topic_change
        and intent not in ("meaning_question", "camera_reject", "greeting", "celebration", "practical", "casual")
        and risk not in ("elevated", "crisis")
        and risk_type == "none"
    )
    high_signal_camera_check = (
        cam_eligible_base
        and (
            minimal_ambiguous
            or (intent == "reluctance" and not repeated_reluctance)
            or (intent == "emotional" and not reason)
        )
        and _is_high_signal_cue(cue, cue_margin)
        and not new_incomplete_event
    )
    ordinary_camera_check = (
        cam_eligible_base
        and can_ask
        and not prev_was_question
        and not reluctant_signal
        and not new_incomplete_event
    )

    ambiguous_seriousness = is_ambiguous_seriousness_question(message)

    # Safety checks always take priority over conversational cooldowns.
    if risk == "elevated" or risk_type == "distress":
        action = "safety_check"
    elif explicit_refusal or repeated_reluctance:
        action = "give_space"
    elif ambiguous_seriousness:
        action = "clarify"
    elif high_signal_camera_check:
        action = "camera_check"
    elif reluctant:
        action = "give_space"
    elif intent == "meaning_question":
        action = "explain_previous"
    elif intent == "camera_reject":
        action = "respond"
    elif intent == "greeting":
        action = "greeting"
    elif intent == "celebration":
        action = "celebration"
    elif intent == "practical":
        action = "practical"
    elif intent == "casual":
        action = "casual"
    elif wants_advice or listen_only:
        action = "respond"
    elif new_incomplete_event:
        action = "explore_event"
        if event_key:
            state.explored_events.append(event_key)
    elif can_ask and feeling and not reason and not prev_was_question:
        action = "explore"
    elif ordinary_camera_check:
        action = "camera_check"
    elif can_ask and prev_was_question and fresh:
        action = "confirm"
    elif can_ask and (should_ask(state, fresh) or (clarification_helps and fresh and topic_change)):
        action = "clarify"
    else:
        action = "respond"

    had_camera_cooldown_before = camera_in_cooldown
    if action == "camera_check":
        state.cue_asked = True
        state.last_camera_check_turn = current_user_turn
    if action in QUESTION_ACTIONS:
        state.last_asked = state.user_turns()
        state.metrics["questions"] += 1

    reply_temp = 0.2 if action == "safety_check" else 0.55
    respond_prompt, cue_supplied = _build_respond_input(
        state, action, cue=cue, wants_advice=wants_advice, listen_only=listen_only,
        ambiguous_seriousness=ambiguous_seriousness,
    )
    camera_skip_reason = None
    if isinstance(cue, dict) and not cue_supplied:
        if risk in ("elevated", "crisis") or risk_type != "none" or action in ("safety", "safety_check"):
            camera_skip_reason = "skipped_safety"
        elif state.cue_rejected:
            camera_skip_reason = "skipped_user_rejected"
        elif had_camera_cooldown_before:
            camera_skip_reason = "skipped_cooldown"
        elif explicit_refusal:
            camera_skip_reason = "skipped_explicit_refusal"
        elif repeated_reluctance:
            camera_skip_reason = "skipped_repeated_reluctance"
        elif reluctant_signal:
            camera_skip_reason = "skipped_context_sufficient"
        elif intent == "practical" or wants_advice:
            camera_skip_reason = "skipped_practical_request"
        elif feeling:
            camera_skip_reason = "skipped_stated_feeling"
        elif (not can_ask or prev_was_question) and not new_incomplete_event and intent not in ("greeting", "celebration", "casual"):
            camera_skip_reason = "skipped_question_cooldown"
        else:
            camera_skip_reason = "skipped_context_sufficient"

    reply = _call_llm(llm, RESPOND, respond_prompt, max_tokens=700, temperature=reply_temp).strip()
    stored_reply = NEUTRAL_CAMERA_TURN if cue_supplied else None
    return _finish(
        state,
        reply,
        action,
        stored_reply=stored_reply,
        cue_supplied=cue_supplied,
        camera_skip_reason=camera_skip_reason,
    )
