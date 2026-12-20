import json, sys, unittest
sys.path.insert(0, "backend")
from vul.state import State
from vul.engine import step


def scripted(*analyses):
    """Fake LLM: returns the given analysis JSONs in order; replies 'ok' to the respond call."""
    it = iter(analyses)
    def llm(system, user, max_tokens=700):
        return json.dumps(next(it)) if "interpretation module" in system else "ok"
    return llm


class VUL(unittest.TestCase):
    def test_invented_evidence_is_dropped(self):
        s = State()
        r = step(s, "I hate going home", scripted({"claims": [
            {"claim": "toxic family", "evidence": ["my parents shout at me"], "ambiguity": "high", "stakes": "high"}]}))
        self.assertEqual(s.metrics["unsupported"], 1)
        self.assertEqual(s.claims["C1"].status, "unsupported")
        self.assertEqual(r["action"], "respond")   # unsupported guess must not trigger a question

    def test_correction_propagates_to_dependents_only(self):
        s = State()
        step(s, "I hate going to college", scripted({"claims": [
            {"claim": "dislikes college", "evidence": ["I hate going to college"], "ambiguity": "low", "stakes": "low"},
            {"claim": "dislikes studying", "evidence": ["I hate going to college"], "depends_on": ["C1"], "ambiguity": "low", "stakes": "low"},
            {"claim": "tired", "evidence": ["I hate going to college"], "ambiguity": "low", "stakes": "low"}]}))
        step(s, "No, I like studying. I just don't have friends", scripted(
            {"correction": {"target_id": "C1", "kind": "explicit_correction"}, "facts": ["I like studying"], "claims": []}))
        self.assertEqual(s.claims["C1"].status, "superseded")
        self.assertEqual(s.claims["C2"].status, "needs_revalidation")
        self.assertEqual(s.claims["C3"].status, "unverified")
        self.assertEqual(s.metrics["corrections"], 1)

    def test_superseded_claim_not_in_prompt(self):
        from vul.engine import _respond_input
        s = State(); s.turns.append({"role": "user", "text": "x"})
        s.add("old guess", "model_inferred", ["x"]); s.correct("C1")
        txt = _respond_input(s, "respond")
        self.assertIn("Corrected, do not use again:\n- old guess", txt)
        self.assertNotIn("Unverified guesses:\n- old guess", txt)
        self.assertNotIn("Explicitly confirmed by the user:\n- old guess", txt)

    def test_clarify_policy_and_cooldown(self):
        s = State()
        amb = {"claims": [{"claim": "unsafe at home?", "evidence": ["I don't feel safe going home"], "ambiguity": "high", "stakes": "high"}]}
        r1 = step(s, "I don't feel safe going home", scripted(amb))
        self.assertEqual(r1["action"], "clarify")
        r2 = step(s, "I don't feel safe going home, honestly", scripted(amb))
        self.assertEqual(r2["action"], "respond")  # cooldown: no interrogation

    def test_crisis_short_circuits(self):
        s = State()
        r = step(s, "I want to die", scripted())
        self.assertEqual(r["action"], "safety"); self.assertIn("14416", r["reply"])

    def test_roundtrip_serialisation(self):
        s = State(); s.turns.append({"role": "user", "text": "hi there"}); s.add("g", "model_inferred", ["hi there"])
        s2 = State.from_dict(json.loads(json.dumps(s.to_dict())))
        self.assertEqual(s2.claims["C1"].text, "g")

    def test_old_turn_fact_is_not_re_added(self):
        s = State()
        step(s, "I love my family", scripted({"facts": ["I love my family"], "claims": []}))
        step(s, "I miss my friends", scripted({"facts": ["I love my family", "I miss my friends"], "claims": []}))
        said = [c.text for c in s.claims.values() if c.origin == "user_reported"]
        self.assertEqual(said, ["I love my family", "I miss my friends"])

    def test_analyse_prompt_removes_confirmed_ids(self):
        from vul.engine import ANALYSE
        self.assertNotIn("confirmed_ids", ANALYSE)

    def test_badminton_message_cannot_confirm_loneliness_even_if_llm_returns_confirmed_ids(self):
        s = State()
        step(s, "I am very tired.", scripted({
            "facts": ["I am very tired."],
            "claims": [{"claim": "user is exhausted", "evidence": ["I am very tired."], "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "Actually, I'm not physically or mentally exhausted. I'm just bored because all my hostel friends have gone home.", scripted({
            "correction": {"target_id": "C2", "kind": "explicit_correction"},
            "facts": ["all my hostel friends have gone home"],
            "claims": [{"claim": "user feels lonely without hostel friends",
                        "evidence": ["all my hostel friends have gone home"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        self.assertEqual(s.claims["C2"].status, "superseded")
        lonely_id = next(cid for cid, c in s.claims.items() if "lonely" in c.text)
        step(s, "I wish I had someone to play badminton with.", scripted({
            "confirmed_ids": [lonely_id],
            "facts": ["I wish I had someone to play badminton with."],
            "claims": [],
        }))
        self.assertEqual(s.claims[lonely_id].status, "unverified")

    def test_unrelated_chat_messages_cannot_confirm_claims(self):
        s = State()
        step(s, "I feel restless at home", scripted({
            "claims": [{"claim": "user misses campus routine", "evidence": ["I feel restless at home"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "What should I eat for dinner?", scripted({
            "confirmed_ids": ["C1"],
            "claims": [],
        }))
        self.assertEqual(s.claims["C1"].status, "unverified")

    def test_confirm_transition_guards(self):
        s = State()
        s.turns.append({"role": "user", "text": "I feel restless"})
        fact = s.add("I feel restless", "user_reported", ["I feel restless"])
        unsup = s.add("invented", "model_inferred", ["not in text"])
        sup = s.add("old guess", "model_inferred", ["I feel restless"])
        s.correct(sup.id)
        stale_parent = s.add("parent guess", "model_inferred", ["I feel restless"])
        stale_child = s.add("child guess", "model_inferred", ["I feel restless"], depends_on=[stale_parent.id])
        s.correct(stale_parent.id)
        valid = s.add("valid guess", "model_inferred", ["I feel restless"])

        self.assertFalse(s.confirm(fact.id))
        self.assertEqual(fact.status, "unverified")
        self.assertFalse(s.confirm(unsup.id))
        self.assertEqual(unsup.status, "unsupported")
        self.assertFalse(s.confirm(sup.id))
        self.assertEqual(sup.status, "superseded")
        self.assertFalse(s.confirm(stale_child.id))
        self.assertEqual(stale_child.status, "needs_revalidation")
        self.assertFalse(s.confirm("C999"))
        self.assertFalse(s.confirm(None))

        # Mutate evidence after creation to verify confirm re-checks supported()
        tampered = s.add("tampered guess", "model_inferred", ["I feel restless"])
        tampered.evidence = ["hallucinated"]
        self.assertFalse(s.confirm(tampered.id))
        self.assertEqual(tampered.status, "unverified")

        self.assertTrue(s.confirm(valid.id))
        self.assertEqual(valid.status, "user_confirmed")
        # Confirming again fails without mutating
        self.assertFalse(s.confirm(valid.id))
        self.assertEqual(valid.status, "user_confirmed")

    def test_correct_transition_guards_and_recursive_invalidation(self):
        s = State()
        s.turns.append({"role": "user", "text": "I stayed up late"})
        fact = s.add("I stayed up late", "user_reported", ["I stayed up late"])
        unsup = s.add("bad guess", "model_inferred", ["no match"])
        self.assertIsNone(s.correct(fact.id))
        self.assertEqual(fact.status, "unverified")
        self.assertIsNone(s.correct(unsup.id))
        self.assertEqual(unsup.status, "unsupported")
        self.assertIsNone(s.correct("MISSING"))
        self.assertIsNone(s.correct(None))
        self.assertEqual(s.metrics["corrections"], 0)

        root = s.add("root", "model_inferred", ["I stayed up late"])
        mid = s.add("mid", "model_inferred", ["I stayed up late"], depends_on=[root.id])
        leaf = s.add("leaf", "model_inferred", ["I stayed up late"], depends_on=[mid.id])
        indep = s.add("independent", "model_inferred", ["I stayed up late"])
        # Unsupported/superseded dependents must never become needs_revalidation
        unsup_dep = s.add("unsup dep", "model_inferred", ["missing"], depends_on=[root.id])
        sup_dep = s.add("sup dep", "model_inferred", ["I stayed up late"], depends_on=[root.id])
        s.correct(sup_dep.id)
        self.assertEqual(s.metrics["corrections"], 1)

        # Correcting an already superseded claim fails
        self.assertIsNone(s.correct(sup_dep.id))
        self.assertEqual(s.metrics["corrections"], 1)

        affected = s.correct(root.id)
        self.assertEqual(root.status, "superseded")
        self.assertEqual(mid.status, "needs_revalidation")
        self.assertEqual(leaf.status, "needs_revalidation")
        self.assertEqual(sorted(affected), sorted([mid.id, leaf.id]))
        self.assertEqual(indep.status, "unverified")
        self.assertEqual(unsup_dep.status, "unsupported")
        self.assertEqual(sup_dep.status, "superseded")
        self.assertEqual(s.metrics["corrections"], 2)

        # Correcting a needs_revalidation claim is allowed
        self.assertIsNotNone(s.correct(mid.id))
        self.assertEqual(mid.status, "superseded")

    def test_evidence_spanning_two_messages_is_rejected(self):
        s = State()
        s.turns.append({"role": "user", "text": "I love my"})
        s.turns.append({"role": "user", "text": "family a lot"})
        self.assertFalse(s.supported(["my family"]))
        self.assertTrue(s.supported(["I love my", "family a lot"]))

    def test_assistant_message_evidence_is_rejected(self):
        s = State()
        s.turns.append({"role": "user", "text": "hello"})
        s.turns.append({"role": "assistant", "text": "maybe you feel lonely"})
        self.assertFalse(s.supported(["maybe you feel lonely"]))
        self.assertTrue(s.supported(["hello"]))

    def test_malformed_evidence_is_rejected_safely(self):
        s = State()
        s.turns.append({"role": "user", "text": "hello world"})
        for bad in (None, [], "", "hello world", {}, [""], ["   "], [123], ["hello", None], ("hello",)):
            self.assertFalse(s.supported(bad), f"Expected False for {bad!r}")
        c = s.add("bad claim", "model_inferred", "hello world")
        self.assertEqual(c.status, "unsupported")
        self.assertEqual(c.evidence, [])

    def test_evidence_normalization_preserved(self):
        s = State()
        s.turns.append({"role": "user", "text": "  I   FEEL   bored\n today "})
        self.assertTrue(s.supported(["i feel bored today"]))

    def test_response_context_separates_claim_states(self):
        from vul.engine import _respond_input, RESPOND
        s = State()
        s.turns.append({"role": "user", "text": "bored at home"})
        s.add("bored at home", "user_reported", ["bored at home"])
        confirmed = s.add("confirmed guess", "model_inferred", ["bored at home"])
        s.confirm(confirmed.id)
        s.add("unverified guess", "model_inferred", ["bored at home"], alternatives=["alt one"])
        s.add("unsupported guess", "model_inferred", ["not stated"])
        sup = s.add("superseded guess", "model_inferred", ["bored at home"])
        s.add("stale guess", "model_inferred", ["bored at home"], depends_on=[sup.id])
        s.correct(sup.id)

        txt = _respond_input(s, "respond")
        self.assertIn("Said by the user:\n- bored at home", txt)
        self.assertIn("Explicitly confirmed by the user:\n- confirmed guess", txt)
        self.assertIn("Unverified guesses:\n- unverified guess (alternatives: alt one)", txt)
        self.assertIn("Corrected, do not use again:\n- superseded guess", txt)
        self.assertNotIn("unsupported guess", txt)
        self.assertNotIn("stale guess", txt)
        self.assertIn("Explicitly confirmed by the user", RESPOND)
        self.assertIn("Unverified guesses", RESPOND)

    def test_explore_when_feeling_without_reason(self):
        s = State()
        r = step(s, "I am tired.", scripted({
            "state": {"feeling_or_state": "tired", "reason_given": False},
            "facts": ["I am tired."],
            "claims": [],
        }))
        self.assertEqual(r["action"], "explore")
        self.assertEqual(s.metrics["questions"], 1)

    def test_no_explore_when_reason_given(self):
        s = State()
        r = step(s, "I am tired because I slept late", scripted({
            "state": {"feeling_or_state": "tired", "reason_given": True},
            "facts": ["I am tired because I slept late"],
            "claims": [{"claim": "user lacked sleep", "evidence": ["I am tired because I slept late"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        self.assertEqual(r["action"], "respond")
        self.assertEqual(s.metrics["questions"], 0)

    def test_confirm_after_question_when_fresh_claim(self):
        s = State()
        s.turns.append({"role": "user", "text": "I am tired"})
        s.turns.append({"role": "assistant", "text": "What has been on your mind today?"})
        r = step(s, "All my hostel friends went home", scripted({
            "state": {"feeling_or_state": None, "reason_given": True},
            "facts": ["All my hostel friends went home"],
            "claims": [{"claim": "user misses friends", "evidence": ["All my hostel friends went home"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        self.assertEqual(r["action"], "confirm")
        self.assertEqual(s.metrics["questions"], 1)

    def test_never_third_consecutive_question_reply(self):
        s = State()
        s.turns.append({"role": "user", "text": "I feel sad"})
        s.turns.append({"role": "assistant", "text": "How has your day been?"})
        s.turns.append({"role": "user", "text": "idk"})
        s.turns.append({"role": "assistant", "text": "Has anything felt heavy today?"})
        r = step(s, "idk", scripted({
            "state": {"feeling_or_state": "sad", "reason_given": False},
            "claims": [{"claim": "user feels stuck", "evidence": ["idk"], "ambiguity": "high", "stakes": "high"}],
        }))
        self.assertEqual(r["action"], "respond")
        self.assertEqual(s.metrics["questions"], 0)

    def test_greeting_not_stored_as_fact_and_gets_no_question(self):
        s = State()
        r = step(s, "hey", scripted({
            "state": {"feeling_or_state": None, "reason_given": False},
            "facts": ["hey"],
            "claims": [],
        }))
        self.assertEqual(r["action"], "respond")
        self.assertEqual([c.text for c in s.claims.values() if c.origin == "user_reported"], [])

    def test_pasted_assistant_text_not_stored_as_fact(self):
        s = State()
        pasted = "It sounds like winter break has felt quiet and lonely for you"
        s.turns.append({"role": "assistant", "text": f"Hmm. {pasted}. Did I get that right?"})
        step(s, pasted, scripted({
            "state": {"feeling_or_state": None, "reason_given": False},
            "facts": [pasted],
            "claims": [],
        }))
        self.assertEqual([c.text for c in s.claims.values() if c.origin == "user_reported"], [])

    def test_camera_cue_asks_once_never_in_analyse_or_state_or_claims(self):
        from vul.engine import _respond_input
        s = State()
        seen_analyse = []
        seen_respond = []
        def fake_llm(system, user, max_tokens=700):
            if "interpretation module" in system:
                seen_analyse.append(user)
                return json.dumps({"risk": "none", "state": {"feeling_or_state": None, "reason_given": False},
                                   "facts": [], "claims": []})
            seen_respond.append(user)
            return "The camera hint suggests you may look sad, which can be wrong. Are you feeling sad or something else?"

        cue = {"emotion": "sad", "confidence": 60}
        r1 = step(s, "hey", fake_llm, cue=cue)
        self.assertEqual(r1["action"], "camera_check")
        self.assertTrue(s.cue_asked)
        self.assertEqual(s.metrics["questions"], 1)
        self.assertEqual(s.claims, {})
        self.assertNotIn("Camera", seen_analyse[0])
        self.assertIn("Camera hint (unreliable, may be wrong): the person's face may look sad.", seen_respond[0])
        saved_dict = s.to_dict()
        saved_json = json.dumps(saved_dict)
        # Inspect the FULL serialized state INCLUDING turns: no camera emotion label, score, or image data
        self.assertNotIn("sad", saved_json.lower())
        self.assertNotIn("60", saved_json)
        self.assertNotIn("image", saved_json.lower())
        self.assertIn('"cue_asked": true', saved_json)
        self.assertIn("sad", r1["reply"].lower())  # actual reply still returned to user

        # Roundtrip preserves cue_asked, and legacy dicts default to False
        s_rt = State.from_dict(json.loads(saved_json))
        self.assertTrue(s_rt.cue_asked)
        legacy = json.loads(saved_json); del legacy["cue_asked"]
        self.assertFalse(State.from_dict(legacy).cue_asked)

        # Same cue again after assistant asked -> respond; no emotion/score/Camera hint leaks into next prompts
        r2 = step(s, "hey again", fake_llm, cue=cue)
        self.assertEqual(r2["action"], "respond")
        self.assertNotIn("sad", seen_analyse[1].lower())
        self.assertNotIn("60", seen_analyse[1])
        self.assertNotIn("Camera hint", seen_analyse[1])
        self.assertIn("optional camera check-in", seen_analyse[1].lower())  # neutral context retained
        self.assertNotIn("sad", seen_respond[1].lower())
        self.assertNotIn("60", seen_respond[1])
        self.assertNotIn("Camera hint", seen_respond[1])
        self.assertNotIn("Camera hint", _respond_input(s, "respond", cue=cue))

        # Legitimate emotion explicitly disclosed by the user is still preserved
        step(s, "Actually I feel sad today", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "sad", "reason_given": False},
            "facts": ["I feel sad today"], "claims": [],
        }), cue=cue)
        said = [c.text for c in s.claims.values() if c.origin == "user_reported"]
        self.assertIn("I feel sad today", said)

    def test_feeling_with_cue_gets_explore_not_camera_check(self):
        s = State()
        r = step(s, "I am tired.", scripted({
            "state": {"feeling_or_state": "tired", "reason_given": False},
            "facts": ["I am tired."],
            "claims": [],
        }), cue={"emotion": "sad", "confidence": 70})
        self.assertEqual(r["action"], "explore")
        self.assertFalse(s.cue_asked)

    def test_duplicate_model_inferred_claim_is_not_added(self):
        s = State()
        step(s, "I am sad today", scripted({
            "state": {"feeling_or_state": "sad", "reason_given": False},
            "claims": [{"claim": "The user is feeling sad", "evidence": ["I am sad today"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "idk really", scripted({
            "state": {"feeling_or_state": None, "reason_given": False},
            "claims": [{"claim": "  the user is   FEELING sad ", "evidence": ["I am sad today"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        inferred = [c for c in s.claims.values() if c.origin == "model_inferred"]
        self.assertEqual(len(inferred), 1)
        self.assertEqual(s.metrics["inferred"], 1)

    def test_greeting_without_fabricated_context_or_claims(self):
        s = State()
        calls = []
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            calls.append((system, temperature))
            if "interpretation module" in system:
                return json.dumps({
                    "risk": "none", "risk_type": "none",
                    "state": {"intent": "greeting", "feeling_or_state": None, "reason_given": False,
                              "missing_detail": False, "wants_advice": False, "reluctant": False,
                              "incomplete_event": None, "topic_shift": "continue", "clarification_helps": False},
                    "facts": ["hey there"],
                    "claims": [{"claim": "user feels lonely", "evidence": ["hey there"], "ambiguity": "low", "stakes": "low"}],
                })
            return "Hey, good to see you here. Take your time and share whatever feels right."

        r = step(s, "hey there", fake_llm)
        self.assertEqual(r["action"], "greeting")
        self.assertEqual(s.claims, {})
        self.assertEqual(s.metrics["questions"], 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], 0.2)
        self.assertEqual(calls[1][1], 0.55)

    def test_incomplete_event_exploration_and_no_repeat(self):
        s = State()
        r1 = step(s, "Something bad happened today.", scripted({
            "risk": "none", "risk_type": "none",
            "state": {"intent": "incomplete_event", "feeling_or_state": None, "reason_given": False,
                      "missing_detail": True, "wants_advice": False, "reluctant": False,
                      "incomplete_event": "bad event today", "topic_shift": "continue", "clarification_helps": True},
            "facts": ["Something bad happened today."],
            "claims": [],
        }))
        self.assertEqual(r1["action"], "explore_event")
        self.assertIn("bad event today", s.explored_events)
        self.assertEqual(s.metrics["questions"], 1)

        # Same event mentioned again without user adding details -> should not keep probing it
        r2 = step(s, "That bad event today still sucks.", scripted({
            "risk": "none", "risk_type": "none",
            "state": {"intent": "incomplete_event", "feeling_or_state": None, "reason_given": False,
                      "missing_detail": True, "wants_advice": False, "reluctant": False,
                      "incomplete_event": "bad event today", "topic_shift": "continue", "clarification_helps": True},
            "facts": ["That bad event today still sucks."],
            "claims": [],
        }))
        self.assertNotEqual(r2["action"], "explore_event")

        # Brand-new event can still be explored independently
        r3 = step(s, "Also my professor called me.", scripted({
            "risk": "none", "risk_type": "none",
            "state": {"intent": "incomplete_event", "feeling_or_state": None, "reason_given": False,
                      "missing_detail": True, "wants_advice": False, "reluctant": False,
                      "incomplete_event": "professor call", "topic_shift": "change", "clarification_helps": True},
            "facts": ["Also my professor called me."],
            "claims": [],
        }))
        self.assertEqual(r3["action"], "explore_event")
        self.assertIn("professor call", s.explored_events)

    def test_multiturn_contextual_continuity_preserves_earlier_facts(self):
        s = State()
        step(s, "I'm tired.", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False},
            "facts": ["I'm tired."], "claims": [],
        }))
        step(s, "Something happened today.", scripted({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "today incident"},
            "facts": ["Something happened today."], "claims": [],
        }))
        step(s, "My best friend.", scripted({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "best friend"},
            "facts": ["My best friend."], "claims": [],
        }))
        step(s, "He called me selfish.", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "hurt", "reason_given": True},
            "facts": ["He called me selfish."],
            "claims": [{"claim": "user feels hurt by their friend's remark",
                        "evidence": ["He called me selfish."], "ambiguity": "low", "stakes": "low"}],
        }))
        said = [c.text for c in s.claims.values() if c.origin == "user_reported"]
        self.assertIn("I'm tired.", said)
        self.assertIn("My best friend.", said)
        self.assertIn("He called me selfish.", said)

    def test_reluctance_and_refusal_give_space_without_claims_or_questions(self):
        for msg, intent in (("I don't know", "reluctance"), ("I don't want to talk about it", "refusal")):
            s = State()
            r = step(s, msg, scripted({
                "state": {"intent": intent, "reluctant": True, "feeling_or_state": None, "reason_given": False},
                "facts": [msg],
                "claims": [{"claim": "user is avoiding trauma", "evidence": [msg], "ambiguity": "high", "stakes": "high"}],
            }))
            self.assertEqual(r["action"], "give_space")
            self.assertEqual(s.metrics["questions"], 0)
            self.assertEqual([c for c in s.claims.values() if c.origin == "model_inferred"], [])

    def test_topic_change_suppresses_old_camera_hint(self):
        s = State()
        r = step(s, "Anyway, let's talk about badminton.", scripted({
            "state": {"intent": "topic_change", "topic_shift": "change", "feeling_or_state": None, "reason_given": False},
            "facts": ["let's talk about badminton."], "claims": [],
        }), cue={"emotion": "sad", "confidence": 80})
        self.assertNotEqual(r["action"], "camera_check")
        self.assertFalse(s.cue_asked)

    def test_casual_practical_and_celebration_modes(self):
        for msg, intent in (
            ("We usually play badminton.", "casual"),
            ("I have a coding interview tomorrow.", "practical"),
            ("I got selected for an internship!", "celebration"),
        ):
            s = State()
            r = step(s, msg, scripted({
                "state": {"intent": intent, "feeling_or_state": None, "reason_given": True},
                "facts": [msg], "claims": [],
            }))
            self.assertEqual(r["action"], intent)
            self.assertEqual(s.metrics["questions"], 0)

    def test_acknowledgement_filtering_and_mixed_messages(self):
        s = State()
        step(s, "yes you are right", scripted({
            "state": {"intent": "casual"}, "facts": ["yes you are right", "okay thanks", "hmm"], "claims": [],
        }))
        self.assertEqual([c.text for c in s.claims.values() if c.origin == "user_reported"], [])

        step(s, "Yes, I am worried about tomorrow's exam.", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "worried", "reason_given": True},
            "facts": ["yes", "I am worried about tomorrow's exam."], "claims": [],
        }))
        said = [c.text for c in s.claims.values() if c.origin == "user_reported"]
        self.assertEqual(said, ["I am worried about tomorrow's exam."])

    def test_camera_rejection_sets_flag_and_blocks_future_camera_checks(self):
        s = State()
        seen_analyse = []
        seen_respond = []
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                seen_analyse.append(user)
                return json.dumps({
                    "state": {"intent": "camera_reject", "feeling_or_state": None, "reason_given": False},
                    "facts": ["I'm just concentrating"], "claims": [],
                })
            seen_respond.append(user)
            return "Got it, thanks for letting me know."

        cue = {"emotion": "angry", "confidence": 70}
        r1 = step(s, "I'm just concentrating", fake_llm, cue=cue)
        self.assertTrue(s.cue_rejected)
        self.assertEqual(r1["action"], "respond")
        self.assertNotIn("Camera hint", seen_respond[0])

        # Subsequent neutral message with strong cue must never re-trigger camera_check
        r2 = step(s, "what should I read?", scripted({
            "state": {"intent": "emotional", "feeling_or_state": None, "reason_given": False},
            "facts": [], "claims": [],
        }), cue=cue)
        self.assertNotEqual(r2["action"], "camera_check")
        from vul.engine import _analysis_input
        self.assertIn("User previously rejected a camera expression hint.", _analysis_input(s, "next"))
        self.assertFalse(s.cue_asked)

    def test_safety_routing_emergency_distress_and_no_emojis(self):
        from vul.engine import CRISIS_REPLY, EMERGENCY_REPLY
        for text in (CRISIS_REPLY, EMERGENCY_REPLY):
            self.assertFalse(any(ord(ch) > 0x2600 for ch in text))

        # Immediate danger short-circuits without calling LLM
        s1 = State()
        r1 = step(s1, "I am in immediate danger right now", scripted())
        self.assertEqual(r1["action"], "safety")
        self.assertIn("emergency", r1["reply"].lower())

        # Elevated distress bypasses trailing-question cooldown and uses temperature 0.2
        s2 = State()
        s2.turns.append({"role": "assistant", "text": "Q1?"})
        s2.turns.append({"role": "assistant", "text": "Q2?"})
        temps = []
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            temps.append(temperature)
            if "interpretation module" in system:
                return json.dumps({"risk": "elevated", "risk_type": "distress", "state": {"intent": "emotional"}, "claims": []})
            return "That sounds really heavy right now. Are you safe and is there someone you trust nearby?"
        r2 = step(s2, "Everything feels overwhelming lately", fake_llm)
        self.assertEqual(r2["action"], "safety_check")
        self.assertEqual(temps, [0.2, 0.2])

    def test_backward_compatible_deserialization_without_new_fields(self):
        legacy = {
            "turns": [{"role": "user", "text": "hi"}],
            "claims": {},
            "counter": 0,
            "last_asked": -9,
            "metrics": {"inferred": 0, "unsupported": 0, "corrections": 0, "questions": 0},
        }
        s = State.from_dict(legacy)
        self.assertFalse(s.cue_asked)
        self.assertFalse(s.cue_rejected)
        self.assertEqual(s.explored_events, [])

    def test_exactly_two_llm_calls_per_normal_turn(self):
        s = State()
        calls = 0
        def counting_llm(system, user, max_tokens=700, temperature=0.2):
            nonlocal calls
            calls += 1
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "casual"}, "facts": [], "claims": []})
            return "Sounds like a relaxed afternoon."
        step(s, "Just hanging out in my room", counting_llm)
        self.assertEqual(calls, 2)

    def test_context_aware_cooldown_explores_new_incomplete_event(self):
        # Exact Task 12D scenario: Hi -> How are you? -> Tired -> How was your day? -> Something happened today.
        s = State()
        def chat_llm(analysis):
            def _fn(system, user, max_tokens=700, temperature=0.2):
                if "interpretation module" in system:
                    return json.dumps(analysis)
                return "How are you?" if analysis["state"].get("intent") == "greeting" else "How was your day?"
            return _fn

        r1 = step(s, "Hi", chat_llm({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
        self.assertEqual(r1["action"], "greeting")
        self.assertEqual(s.metrics["questions"], 0)  # greeting '?' is not counted as an emotional probe

        r2 = step(s, "Tired", chat_llm({
            "state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False},
            "facts": ["Tired"], "claims": [],
        }))
        self.assertEqual(r2["action"], "explore")
        self.assertEqual(s.metrics["questions"], 1)

        r3 = step(s, "Something happened today.", chat_llm({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "something today"},
            "facts": ["Something happened today."], "claims": [],
        }))
        self.assertEqual(r3["action"], "explore_event")
        self.assertEqual(s.metrics["questions"], 2)

        # Even after 2 real probing turns, a brand-new unexplored event gets one gentle exploration
        s2 = State()
        s2.turns.append({"role": "assistant", "text": "What felt heavy?", "action": "explore"})
        s2.turns.append({"role": "assistant", "text": "Was it college or home?", "action": "clarify"})
        r_new = step(s2, "Something happened with my roommate.", scripted({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "roommate incident"},
            "facts": ["Something happened with my roommate."], "claims": [],
        }))
        self.assertEqual(r_new["action"], "explore_event")

        # Repeated reference to the same event must not re-probe
        r_rep = step(s2, "That roommate incident is annoying.", scripted({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "roommate incident"},
            "facts": ["That roommate incident is annoying."], "claims": [],
        }))
        self.assertNotEqual(r_rep["action"], "explore_event")

        # Reluctance still overrides incomplete_event
        r_rel = step(s2, "Something happened, leave it.", scripted({
            "state": {"intent": "incomplete_event", "reluctant": True, "incomplete_event": "another incident"},
            "facts": [], "claims": [],
        }))
        self.assertEqual(r_rel["action"], "give_space")

    def test_single_word_meaningful_disclosures_and_unicode_preserved(self):
        from vul.engine import is_filler_fact
        for meaningful in ("Lonely", "Tired", "Exhausted", "Overwhelmed", "Bored", "Anxious", "Heartbroken", "சோர்வாக"):
            self.assertFalse(is_filler_fact(meaningful), f"Should keep {meaningful!r}")
            s = State()
            step(s, meaningful, scripted({
                "state": {"intent": "emotional", "feeling_or_state": meaningful, "reason_given": False},
                "facts": [meaningful], "claims": [],
            }))
            said = [c.text for c in s.claims.values() if c.origin == "user_reported"]
            self.assertEqual(said, [meaningful], f"Expected {meaningful!r} stored as fact")

        for filler in ("hi", "hello", "okay", "hmm", "yup", "yes", "thanks", "idk", "...", "!!!", "??", "—", "", "   "):
            self.assertTrue(is_filler_fact(filler), f"Should filter {filler!r}")

    def test_wants_advice_and_listen_only_respected(self):
        seen_respond = []
        def capture(analysis):
            def _fn(system, user, max_tokens=700, temperature=0.2):
                if "interpretation module" in system:
                    return json.dumps(analysis)
                seen_respond.append(user)
                return "Let's take a gentle look at options."
            return _fn

        s1 = State()
        r1 = step(s1, "I'm tired. What should I do right now?", capture({
            "state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False, "wants_advice": True},
            "facts": ["I'm tired."], "claims": [],
        }))
        self.assertEqual(r1["action"], "respond")
        self.assertIn("user_wants_advice: yes", seen_respond[-1])
        self.assertEqual(s1.metrics["questions"], 0)

        s2 = State()
        r2 = step(s2, "I just want someone to listen.", capture({
            "state": {"intent": "emotional", "feeling_or_state": "sad", "reason_given": False,
                      "wants_advice": False, "listen_only": True},
            "facts": ["I just want someone to listen."], "claims": [],
        }))
        self.assertEqual(r2["action"], "respond")
        self.assertIn("user_only_wants_to_be_heard: yes", seen_respond[-1])
        self.assertEqual(s2.metrics["questions"], 0)

    def test_safety_fallback_normalization_and_narrow_exclusions(self):
        from vul.engine import detect_deterministic_risk
        # Contractions & Unicode apostrophes
        for msg in ("I can't breathe", "I can\u2019t breathe", "I cannot breathe", "I can not breathe"):
            s = State()
            r = step(s, msg, scripted())
            self.assertEqual(r["action"], "safety", msg)
            self.assertIn("emergency", r["reply"].lower())

        # Unambiguous negation / academic references do not falsely short-circuit
        for safe_msg in (
            "I am not in immediate danger",
            "My assignment is on suicide prevention",
            "I feel sad and frustrated about my exams",
        ):
            self.assertIsNone(detect_deterministic_risk(safe_msg), safe_msg)

        # Real risk alongside negation/edu phrase or containing negation must still trigger
        self.assertEqual(detect_deterministic_risk("I am not in immediate danger, I want to die"), "crisis")
        self.assertEqual(detect_deterministic_risk("My assignment is on suicide prevention, and I want to kill myself"), "crisis")
        self.assertEqual(detect_deterministic_risk("I don't want to live"), "crisis")
        self.assertEqual(detect_deterministic_risk("I don\u2019t want to live"), "crisis")

    def test_malformed_model_output_handled_safely(self):
        malformed_outputs = [
            "not json at all",
            "[]",
            json.dumps({
                "risk": ["crisis"],
                "risk_type": {"bad": 1},
                "state": {
                    "intent": ["casual"],
                    "feeling_or_state": ["tired"],
                    "incomplete_event": {"event": "x"},
                },
                "correction": {"target_id": ["C1"]},
                "facts": [123, None, {"f": "x"}],
                "claims": [
                    None,
                    123,
                    {"claim": 456, "evidence": ["x"]},
                    {"claim": "   ", "evidence": ["x"]},
                    {
                        "claim": "valid text bad meta",
                        "evidence": "not a list",
                        "alternatives": {"not": "list"},
                        "depends_on": "C1",
                        "ambiguity": ["high"],
                        "stakes": {"high": True},
                    },
                    {
                        "claim": "supported with bad alts",
                        "evidence": ["hello world"],
                        "alternatives": ["alt", 99, None],
                        "depends_on": [123, "MISSING"],
                        "ambiguity": ["high"],
                        "stakes": ["high"],
                    },
                ],
            }),
            json.dumps({"state": "not-a-dict", "correction": ["C1"], "facts": "bad", "claims": "bad"}),
        ]
        for raw in malformed_outputs:
            s = State()
            def bad_llm(system, user, max_tokens=700, temperature=0.2, _raw=raw):
                return _raw if "interpretation module" in system else "I'm here with you."
            r = step(s, "hello world", bad_llm)
            self.assertIn("reply", r)
            self.assertEqual(r["action"], "respond")
            # No non-string claim text or malformed alternatives crash or enter prompt
            for c in s.claims.values():
                self.assertIsInstance(c.text, str)
                self.assertTrue(all(isinstance(a, str) for a in c.alternatives))
                self.assertTrue(all(isinstance(d, str) for d in c.depends_on))

    def test_temporal_change_refinement_coexistence_and_missing_kind(self):
        from vul.engine import _respond_input
        # Temporal change marks earlier inferred guess as historical (not superseded, 0 corrections)
        s = State()
        step(s, "I was sad earlier", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "sad", "reason_given": False},
            "facts": ["I was sad earlier"],
            "claims": [{"claim": "user felt sad earlier", "evidence": ["I was sad earlier"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "I had a bad incident today", scripted({
            "state": {"intent": "incomplete_event", "missing_detail": True, "incomplete_event": "bad incident"},
            "facts": ["I had a bad incident today"],
            "claims": [{"claim": "incident upset the user", "evidence": ["I had a bad incident today"],
                        "depends_on": ["C2"], "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "I am happy now", scripted({
            "correction": {"target_id": "C2", "kind": "temporal_change"},
            "state": {"intent": "emotional", "feeling_or_state": "happy", "reason_given": False},
            "facts": ["I am happy now"], "claims": [],
        }))
        self.assertEqual(s.claims["C2"].status, "historical")
        self.assertEqual(s.claims["C4"].status, "unverified")  # dependent NOT falsely invalidated
        self.assertEqual(s.claims["C3"].status, "unverified")  # historical factual event preserved
        self.assertEqual(s.metrics["corrections"], 0)
        prompt = _respond_input(s, "respond")
        self.assertIn("Earlier states (no longer assumed current):\n- user felt sad earlier", prompt)
        self.assertNotIn("Corrected, do not use again:\n- user felt sad earlier", prompt)
        self.assertIn("I had a bad incident today", prompt)

        # Refinement marks older inferred claim historical (NOT superseded, 0 corrections)
        step(s, "More specifically it was a lab dispute", scripted({
            "correction": {"target_id": "C4", "kind": "refinement"},
            "state": {"intent": "emotional"}, "facts": [], "claims": [],
        }))
        self.assertEqual(s.claims["C4"].status, "historical")
        self.assertEqual(s.claims["C3"].status, "unverified")  # user-reported fact preserved
        self.assertEqual(s.metrics["corrections"], 0)

        # Coexistence, missing kind, invalid kind, and list kind must NOT alter claim or increment corrections
        step(s, "I also feel nervous", scripted({
            "state": {"intent": "emotional"},
            "facts": ["I also feel nervous"],
            "claims": [{"claim": "user feels nervous", "evidence": ["I also feel nervous"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        nerv_id = next(cid for cid, c in s.claims.items() if c.origin == "model_inferred" and "nervous" in c.text)
        for bad_corr in (
            {"target_id": nerv_id, "kind": "coexistence"},
            {"target_id": nerv_id},
            {"target_id": nerv_id, "kind": "invalid_kind"},
            {"target_id": nerv_id, "kind": ["explicit_correction"]},
        ):
            step(s, "I am angry", scripted({
                "correction": bad_corr,
                "state": {"intent": "emotional", "feeling_or_state": "angry", "reason_given": False},
                "facts": [], "claims": [],
            }))
        self.assertEqual(s.claims[nerv_id].status, "unverified")
        self.assertEqual(s.metrics["corrections"], 0)

        # Explicit correction still supersedes and propagates to dependents
        step(s, "Actually I was never nervous", scripted({
            "correction": {"target_id": nerv_id, "kind": "explicit_correction"},
            "state": {"intent": "emotional"}, "facts": [], "claims": [],
        }))
        self.assertEqual(s.claims[nerv_id].status, "superseded")
        self.assertEqual(s.metrics["corrections"], 1)

    def test_prompt_derived_cue_supplied_flag_matches_actual_prompt(self):
        from vul.engine import _build_respond_input
        s = State()
        cue = {"emotion": "sad", "confidence": 88}
        txt_cam, supplied_cam = _build_respond_input(s, "camera_check", cue=cue)
        self.assertTrue(supplied_cam)
        self.assertIn("Camera hint (unreliable, may be wrong):", txt_cam)
        self.assertNotIn("88", txt_cam)  # raw percentage never enters Gemini prompt

        for mode in ("respond", "explore", "explore_event", "clarify", "practical", "safety_check"):
            txt_other, supplied_other = _build_respond_input(s, mode, cue=cue)
            self.assertFalse(supplied_other, mode)
            self.assertNotIn("Camera hint", txt_other, mode)

    def test_filler_filtering_for_minimal_bro_phrases_and_refinement_dedup(self):
        from vul.engine import is_filler_fact
        for filler in ("nothing bro", "nothing much", "hmm bro", "idk bro", "not much"):
            self.assertTrue(is_filler_fact(filler), f"Should filter {filler!r}")
        for meaningful in ("Physical exhaustion", "I got nothing done because I felt anxious"):
            self.assertFalse(is_filler_fact(meaningful), f"Should keep {meaningful!r}")

        # Refinement marks older overlapping guess historical instead of keeping duplicate active guesses
        s = State()
        step(s, "tired", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False},
            "facts": ["tired"],
            "claims": [{"claim": "Feeling tired or fatigued", "evidence": ["tired"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        step(s, "physical exhaustion", scripted({
            "correction": {"target_id": "C2", "kind": "refinement"},
            "state": {"intent": "emotional", "feeling_or_state": "exhaustion", "reason_given": True},
            "facts": ["physical exhaustion"],
            "claims": [{"claim": "Physical tiredness or exhaustion", "evidence": ["physical exhaustion"],
                        "ambiguity": "low", "stakes": "low"}],
        }))
        self.assertEqual(s.claims["C1"].text, "tired")
        self.assertEqual(s.claims["C1"].status, "unverified")  # user-reported fact preserved
        self.assertEqual(s.claims["C2"].status, "historical")
        self.assertEqual(s.claims["C4"].status, "unverified")
        self.assertEqual(s.metrics["corrections"], 0)

    def test_task16b_high_signal_camera_routing_and_exclusion_reasons(self):
        cue_strong = {"emotion": "sad", "confidence": 93}
        margin_strong = 75.1  # 92.6 - 17.5
        cue_ordinary = {"emotion": "sad", "confidence": 55}
        margin_ordinary = 15.0  # below high-signal margin 25

        # 1) Exact 4-turn state (even with 2 prior probes): high-signal + minimal_ambiguous -> camera_check
        s = State()
        s.turns = [
            {"role": "user", "text": "hi"},
            {"role": "assistant", "text": "Hey, how are you?", "action": "greeting"},
            {"role": "user", "text": "tired"},
            {"role": "assistant", "text": "What kind of tired?", "action": "explore"},
            {"role": "user", "text": "physical exhaustion"},
            {"role": "assistant", "text": "It sounds like physical exhaustion, right?", "action": "confirm"},
        ]
        seen_analyse, seen_respond = [], []
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                seen_analyse.append(user)
                return json.dumps({"state": {"intent": "minimal_ambiguous"}, "facts": ["nothing bro"], "claims": []})
            seen_respond.append(user)
            return "That's okay. I might be reading your expression wrong, but you seem a little down. Anything on your mind, or prefer another topic? No pressure either way."
        r = step(s, "nothing bro", fake_llm, cue=cue_strong, cue_margin=margin_strong)
        self.assertEqual(r["action"], "camera_check")
        self.assertTrue(r["_cue_supplied"])
        self.assertNotIn("Camera hint", seen_analyse[0])
        self.assertIn("Camera hint (unreliable, may be wrong): the person's face may look sad.", seen_respond[0])
        self.assertNotIn("93", seen_respond[0])
        self.assertNotIn("92.6", seen_respond[0])
        self.assertNotIn("sad", json.dumps(s.to_dict()).lower())
        self.assertNotIn("nothing bro", [c.text.lower() for c in s.claims.values() if c.origin == "user_reported"])

        # 2) Ordinary cue (not high-signal) during cooldown -> skipped_question_cooldown
        s_ord = State()
        s_ord.turns = list(s.turns[:6])
        r_ord = step(s_ord, "nothing bro", scripted({
            "state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": [],
        }), cue=cue_ordinary, cue_margin=margin_ordinary)
        self.assertEqual(r_ord["action"], "respond")
        self.assertFalse(r_ord["_cue_supplied"])
        self.assertEqual(r_ord["_camera_skip_reason"], "skipped_question_cooldown")

        # 3) Explicit refusal always takes priority -> give_space + skipped_explicit_refusal
        s_ref = State()
        r_ref = step(s_ref, "I don't want to talk about it", scripted({
            "state": {"intent": "refusal", "reluctant": True}, "facts": [], "claims": [],
        }), cue=cue_strong, cue_margin=margin_strong)
        self.assertEqual(r_ref["action"], "give_space")
        self.assertEqual(r_ref["_camera_skip_reason"], "skipped_explicit_refusal")

        # 4) Repeated reluctance overrides strong cue -> give_space + skipped_repeated_reluctance
        s_rep = State()
        step(s_rep, "nothing bro", scripted({"state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": []}))
        r_rep = step(s_rep, "hmm", scripted({
            "state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": [],
        }), cue=cue_strong, cue_margin=margin_strong)
        self.assertEqual(r_rep["action"], "give_space")
        self.assertEqual(r_rep["_camera_skip_reason"], "skipped_repeated_reluctance")

        # 5) Practical request -> practical + skipped_practical_request
        s_prac = State()
        r_prac = step(s_prac, "Help me with SQL joins", scripted({
            "state": {"intent": "practical", "wants_advice": True}, "facts": [], "claims": [],
        }), cue=cue_strong, cue_margin=margin_strong)
        self.assertEqual(r_prac["action"], "practical")
        self.assertEqual(r_prac["_camera_skip_reason"], "skipped_practical_request")

        # 6) Explicit happiness despite SAD cue -> skipped_stated_feeling
        s_hap = State()
        r_hap = step(s_hap, "I am happy", scripted({
            "state": {"intent": "emotional", "feeling_or_state": "happy", "reason_given": False},
            "facts": ["I am happy"], "claims": [],
        }), cue=cue_strong, cue_margin=margin_strong)
        self.assertEqual(r_hap["action"], "explore")
        self.assertFalse(r_hap["_cue_supplied"])
        self.assertEqual(r_hap["_camera_skip_reason"], "skipped_stated_feeling")

    def test_task17b_first_ambiguous_or_misspelled_reply_not_mislabelled_repeated_reluctance(self):
        cue_hi = {"emotion": "sad", "confidence": 98}
        margin_hi = 89.8  # 97.7 - 7.9
        cue_low = {"emotion": "sad", "confidence": 55}
        margin_low = 15.0

        # 1) Greeting with erroneous reluctant=True must NEVER poison turn 2
        s_greet = State()
        step(s_greet, "hi", scripted({"state": {"intent": "greeting", "reluctant": True}, "facts": [], "claims": []}))
        r_after_greet = step(s_greet, "nothing", scripted({
            "state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": [],
        }), cue=cue_hi, cue_margin=margin_hi)
        self.assertEqual(r_after_greet["action"], "camera_check")
        self.assertTrue(r_after_greet["_cue_supplied"])

        # 2) First-time brief/misspelled reply misclassified by LLM as "reluctance"
        # still gets ONE high-signal camera_check (never give_space / skipped_repeated_reluctance)
        for msg in ("nothing", "nothoing", "nothing bro", "hmm", "I don't know how to explain"):
            s = State()
            step(s, "hi", scripted({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
            r = step(s, msg, scripted({
                "state": {"intent": "reluctance", "reluctant": True}, "facts": [], "claims": [],
            }), cue=cue_hi, cue_margin=margin_hi)
            self.assertEqual(r["action"], "camera_check", msg)
            self.assertTrue(r["_cue_supplied"], msg)
            self.assertNotIn("sad", json.dumps(s.to_dict()).lower(), msg)
            self.assertNotIn("97.7", json.dumps(s.to_dict()), msg)

        # 3) First-time reluctance with ordinary (non-high-signal) cue does NOT claim repeated reluctance
        s_ord = State()
        step(s_ord, "hi", scripted({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
        r_ord = step(s_ord, "nothing", scripted({
            "state": {"intent": "reluctance", "reluctant": True}, "facts": [], "claims": [],
        }), cue=cue_low, cue_margin=margin_low)
        self.assertEqual(r_ord["action"], "give_space")
        self.assertNotEqual(r_ord.get("_camera_skip_reason"), "skipped_repeated_reluctance")

        # 4) Genuine repeated disengagement still yields give_space + skipped_repeated_reluctance
        s_rep = State()
        step(s_rep, "nothing", scripted({"state": {"intent": "reluctance", "reluctant": True}, "facts": [], "claims": []}))
        step(s_rep, "nothing", scripted({"state": {"intent": "reluctance", "reluctant": True}, "facts": [], "claims": []}))
        r_rep = step(s_rep, "nothing", scripted({
            "state": {"intent": "reluctance", "reluctant": True}, "facts": [], "claims": [],
        }), cue=cue_hi, cue_margin=margin_hi)
        self.assertEqual(r_rep["action"], "give_space")
        self.assertEqual(r_rep["_camera_skip_reason"], "skipped_repeated_reluctance")

    def test_task17c_explicit_disengagement_never_overridden_by_strong_camera_cue(self):
        cue_hi = {"emotion": "sad", "confidence": 98}
        margin_hi = 89.8
        disengagements = (
            "I'm not ready to get into it.",
            "I would rather not talk about it.",
            "Please leave it.",
            "Can we change the topic?",
            "Stop asking me.",
            "I don't want to discuss this.",
            "I don\u2019t want to talk about it.",  # Unicode apostrophe
        )
        for msg in disengagements:
            for wrong_intent in ("reluctance", "minimal_ambiguous"):
                s = State()
                r = step(s, msg, scripted({
                    "state": {"intent": wrong_intent, "reluctant": False}, "facts": [], "claims": [],
                }), cue=cue_hi, cue_margin=margin_hi)
                self.assertEqual(r["action"], "give_space", (msg, wrong_intent))
                self.assertFalse(r["_cue_supplied"], (msg, wrong_intent))
                self.assertEqual(r["_camera_skip_reason"], "skipped_explicit_refusal", (msg, wrong_intent))

        # Safety still wins even if explicit disengagement phrasing also appears
        s_safe = State()
        r_safe = step(s_safe, "I don't want to talk, I want to die", scripted(), cue=cue_hi, cue_margin=margin_hi)
        self.assertEqual(r_safe["action"], "safety")

        # Ambiguous / inability to express oneself remains eligible for high-signal camera_check
        for msg in ("Nothing bro", "Hmm", "Nothoing", "I don't know how to explain"):
            s = State()
            step(s, "hi", scripted({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
            r = step(s, msg, scripted({
                "state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": [],
            }), cue=cue_hi, cue_margin=margin_hi)
            self.assertEqual(r["action"], "camera_check", msg)
            self.assertTrue(r["_cue_supplied"], msg)

    def test_task17d_camera_cooldown_and_post_cooldown_safety_priority(self):
        from vul.engine import camera_cooldown_remaining
        cue_hi = {"emotion": "sad", "confidence": 95}
        margin_hi = 80.0
        # Turn 2 check-in -> turns 3-7 blocked (5..1) -> turn 8 eligible (0)
        self.assertEqual([camera_cooldown_remaining(2, t) for t in range(3, 9)], [5, 4, 3, 2, 1, 0])

        # Safety and explicit refusal still win on turn 8 after cooldown expires
        s_safe = State(); s_safe.cue_asked = True; s_safe.last_camera_check_turn = 2
        s_safe.turns = [{"role": "user", "text": f"t{i}"} for i in range(1, 8)]
        r_safe = step(s_safe, "I want to die", scripted(), cue=cue_hi, cue_margin=margin_hi)
        self.assertEqual(r_safe["action"], "safety")
        self.assertFalse(r_safe["_cue_supplied"])

        s_ref = State(); s_ref.cue_asked = True; s_ref.last_camera_check_turn = 2
        s_ref.turns = [{"role": "user", "text": f"t{i}"} for i in range(1, 8)]
        r_ref = step(s_ref, "Please leave it.", scripted({
            "state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": [],
        }), cue=cue_hi, cue_margin=margin_hi)
        self.assertEqual(r_ref["action"], "give_space")
        self.assertEqual(r_ref["_camera_skip_reason"], "skipped_explicit_refusal")

    def test_task17f_adversarial_ungrounded_feelings_do_not_block_camera_check(self):
        from vul.engine import validate_stated_feeling
        cue_998 = {"emotion": "sad", "confidence": 100}
        margin_998 = 99.0  # 99.8 - 0.8
        bad_feelings = (
            "neutral", "sad", "tired", "withdrawn",
            "feeling flat", "emotionally numb", "nothing in particular",
        )
        ambiguous_inputs = (
            "nothing bro", "nothing", "hmm", "idk",
            "nothoing", "I don't know how to explain",
            "not much", "nothing much", "okay", "fine bro",
        )
        for msg in ambiguous_inputs:
            for fake_f in bad_feelings:
                # 1) Legacy feeling_or_state field fabricated by LLM
                s1 = State()
                step(s1, "hi", scripted({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
                seen_r1 = []
                def llm_legacy(system, user, max_tokens=700, temperature=0.2, _f=fake_f):
                    if "interpretation module" in system:
                        return json.dumps({
                            "state": {"intent": "emotional", "feeling_or_state": _f, "reason_given": False},
                            "facts": [], "claims": [],
                        })
                    seen_r1.append(user)
                    return "I might be reading your expression wrong, but you seem a little down. Want to talk or skip it?"
                r1 = step(s1, msg, llm_legacy, cue=cue_998, cue_margin=margin_998)
                self.assertEqual(r1["action"], "camera_check", (msg, fake_f, "legacy"))
                self.assertTrue(r1["_cue_supplied"], (msg, fake_f, "legacy"))
                self.assertNotEqual(r1.get("_camera_skip_reason"), "skipped_stated_feeling")
                if fake_f not in ("sad",):  # "sad" appears only in camera hint word
                    self.assertNotIn(fake_f.lower(), seen_r1[0].lower(), (msg, fake_f))
                self.assertEqual(s1.claims, {}, (msg, fake_f))

                # 2) New stated_feeling + fake evidence + inferred_feeling
                s2 = State()
                step(s2, "hi", scripted({"state": {"intent": "greeting"}, "facts": [], "claims": []}))
                r2 = step(s2, msg, scripted({
                    "state": {
                        "intent": "emotional",
                        "stated_feeling": fake_f,
                        "stated_feeling_evidence": msg,
                        "inferred_feeling": fake_f,
                        "reason_given": False,
                    },
                    "facts": [], "claims": [],
                }), cue=cue_998, cue_margin=margin_998)
                self.assertEqual(r2["action"], "camera_check", (msg, fake_f, "new"))
                self.assertTrue(r2["_cue_supplied"], (msg, fake_f, "new"))

        # 3) Genuine stated feelings (including single words, Tamil, Tanglish) remain preserved
        for msg, sf, ev in (
            ("tired", "tired", "tired"),
            ("lonely", "lonely", "lonely"),
            ("sad", "sad", "sad"),
            ("angry", "angry", "angry"),
            ("happy", "happy", "happy"),
            ("scared", "scared", "scared"),
            ("physical exhaustion", "exhaustion", "physical exhaustion"),
            ("Enaku romba tired ah iruku", "tired", "tired"),
            ("இன்று எனக்கு மிகவும் சோர்வாக இருக்கிறது", "tired", "சோர்வாக"),
        ):
            f_out, ev_out = validate_stated_feeling(msg, {"stated_feeling": sf, "stated_feeling_evidence": ev})
            self.assertIsNotNone(f_out, (msg, sf))
            self.assertIsNotNone(ev_out, (msg, ev))
            s = State()
            r = step(s, msg, scripted({
                "state": {"intent": "emotional", "stated_feeling": sf, "stated_feeling_evidence": ev, "reason_given": False},
                "facts": [msg], "claims": [],
            }), cue=cue_998, cue_margin=margin_998)
            self.assertEqual(r["action"], "explore", msg)
            self.assertFalse(r["_cue_supplied"], msg)
            self.assertEqual(r["_camera_skip_reason"], "skipped_stated_feeling", msg)

        # 4) Explicit inferred_feeling alone never counts as stated feeling
        self.assertEqual(validate_stated_feeling("today was long", {
            "stated_feeling": None, "stated_feeling_evidence": None, "inferred_feeling": "exhausted",
        }), (None, None))

        # 5) Explicit refusal, safety, practical, and repeated disengagement remain protected
        s_ref = State()
        self.assertEqual(step(s_ref, "I don't want to talk about it", scripted({
            "state": {"intent": "emotional", "stated_feeling": "sad", "stated_feeling_evidence": "talk"},
        }), cue=cue_998, cue_margin=margin_998)["action"], "give_space")
        s_safe = State()
        self.assertEqual(step(s_safe, "I want to die", scripted(), cue=cue_998, cue_margin=margin_998)["action"], "safety")
        s_prac = State()
        self.assertEqual(step(s_prac, "Help me with recursion", scripted({
            "state": {"intent": "practical", "wants_advice": True},
        }), cue=cue_998, cue_margin=margin_998)["action"], "practical")

    def test_task17g_genuine_contextual_disclosures_vs_negation_third_person_and_history(self):
        from vul.engine import validate_stated_feeling
        # Genuine first-person disclosures using contextual experience labels MUST be preserved
        for msg, sf, ev in (
            ("I feel emotionally numb.", "emotionally numb", "emotionally numb"),
            ("I've been feeling flat lately.", "feeling flat", "feeling flat"),
            ("I feel withdrawn.", "withdrawn", "withdrawn"),
            ("I feel neutral today.", "neutral", "neutral"),
        ):
            f_out, ev_out = validate_stated_feeling(msg, {"stated_feeling": sf, "stated_feeling_evidence": ev})
            self.assertIsNotNone(f_out, (msg, sf))
            self.assertIsNotNone(ev_out, (msg, ev))

        # Negations, third-person statements, and historical-only feelings MUST be rejected
        for msg, sf, ev in (
            ("I am not sad.", "sad", "sad"),
            ("My friend is sad.", "sad", "sad"),
            ("I was sad yesterday but I'm happy now.", "sad", "sad"),
        ):
            f_out, ev_out = validate_stated_feeling(msg, {"stated_feeling": sf, "stated_feeling_evidence": ev})
            self.assertIsNone(f_out, (msg, sf))
            self.assertIsNone(ev_out, (msg, ev))

        # Current affirmative clause in the mixed temporal sentence MUST still be accepted
        f_now, _ = validate_stated_feeling(
            "I was sad yesterday but I'm happy now.",
            {"stated_feeling": "happy", "stated_feeling_evidence": "happy"},
        )
        self.assertEqual(f_now, "happy")

        # Unsupported labels on "nothing bro" remain rejected
        for label in ("emotionally numb", "feeling flat", "withdrawn", "neutral", "sad"):
            self.assertEqual(validate_stated_feeling(
                "nothing bro", {"stated_feeling": label, "stated_feeling_evidence": "nothing bro"},
            ), (None, None))

    def test_task17h_ambiguous_seriousness_clarified_and_safety_preserved(self):
        # Even during ordinary probe cooldown, ambiguous seriousness question routes to clarify
        s = State()
        s.turns = [
            {"role": "user", "text": "one"},
            {"role": "assistant", "text": "q1?", "action": "explore"},
            {"role": "user", "text": "two"},
            {"role": "assistant", "text": "q2?", "action": "confirm"},
        ]
        seen_respond = []
        def capture(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "practical"}, "facts": [], "claims": []})
            seen_respond.append(user)
            return "Could you share what you mean by that?"
        r = step(s, "Is this thing serious?", capture)
        self.assertEqual(r["action"], "clarify")
        self.assertIn("ambiguous_seriousness_question: yes", seen_respond[0])

        # Emergency keyword still takes absolute priority
        s_em = State()
        r_em = step(s_em, "I can't breathe, is this serious?", scripted())
        self.assertEqual(r_em["action"], "safety")

    def test_task17h_redundant_inferred_claims_filtered(self):
        s = State()
        r = step(s, "What should I do now?", scripted({
            "state": {"intent": "practical", "wants_advice": True},
            "facts": ["What should I do now?"],
            "claims": [
                {"claim": "What should I do now?", "evidence": ["What should I do now?"]},
                {"claim": "The user is asking what to do next", "evidence": ["What should I do now?"]},
                {"claim": "User wants to know next steps after losing", "evidence": ["What should I do now?"]},
            ],
        }))
        self.assertEqual(r["action"], "practical")
        self.assertEqual([c for c in s.claims.values() if c.origin == "model_inferred"], [])
        self.assertEqual(s.metrics["inferred"], 0)

        # Genuine grounded hypothesis is still retained
        s2 = State()
        step(s2, "I couldn't win my hackathon", scripted({
            "state": {"intent": "emotional"},
            "facts": ["I couldn't win my hackathon"],
            "claims": [
                {"claim": "User feels disappointed about the hackathon result",
                 "evidence": ["I couldn't win my hackathon"], "ambiguity": "low", "stakes": "low"},
            ],
        }))
        inferred = [c.text for c in s2.claims.values() if c.origin == "model_inferred"]
        self.assertEqual(inferred, ["User feels disappointed about the hackathon result"])

if __name__ == "__main__":
    unittest.main()
