import io, json, os, sys, time, unittest
from unittest import mock
sys.path.insert(0, "backend")
sys.modules["boto3"] = mock.MagicMock()           # no AWS needed for this test
os.environ.update(TABLE="t", GEMINI_MODEL="gemini-test", GEMINI_KEY_PARAM="/thaw/gemini-key", LLM_PROVIDER="gemini")
import handler
from vul.state import State


class FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): pass


class FakeConditionalCheckFailed(Exception):
    def __init__(self):
        super().__init__("ConditionalCheckFailedException")
        self.response = {"Error": {"Code": "ConditionalCheckFailedException"}}


class FakeTable:
    """In-memory DynamoDB mock enforcing Thaw's ConditionExpression rules."""
    def __init__(self):
        self.items = {}
        self.put_calls = 0

    def get_item(self, Key):
        item = self.items.get(Key["pk"])
        return {"Item": dict(item)} if item is not None else {}

    def put_item(self, Item, ConditionExpression=None, ExpressionAttributeNames=None, ExpressionAttributeValues=None):
        self.put_calls += 1
        pk = Item["pk"]
        existing = self.items.get(pk)
        if ConditionExpression == "attribute_not_exists(pk)":
            if existing is not None:
                raise FakeConditionalCheckFailed()
        elif ConditionExpression == "attribute_exists(pk) AND attribute_not_exists(#v)":
            if existing is None or "version" in existing:
                raise FakeConditionalCheckFailed()
        elif ConditionExpression == "attribute_exists(pk) AND #v = :expected":
            expected = ExpressionAttributeValues[":expected"]
            if existing is None or existing.get("version") != expected:
                raise FakeConditionalCheckFailed()
        self.items[pk] = dict(Item)

    def delete_item(self, Key):
        self.items.pop(Key["pk"], None)


def _seed_state(table, sid, state, version=1, ttl_offset=3600):
    item = {"pk": sid, "state": json.dumps(state.to_dict()), "ttl": int(time.time()) + ttl_offset}
    if version is not None:
        item["version"] = version
    table.items[sid] = item


class GeminiPath(unittest.TestCase):
    def test_request_and_parse(self):
        handler._key = "KEY123"
        payload = {"candidates": [{"content": {"parts": [{"text": "he"}, {"text": "llo"}]}}]}
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(json.dumps(payload).encode())) as u:
            self.assertEqual(handler.llm("sys", "hi"), "hello")
            req = u.call_args[0][0]
            self.assertIn("gemini-test:generateContent", req.full_url)
            self.assertEqual(req.get_header("X-goog-api-key"), "KEY123")
            body = json.loads(req.data)
            self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "sys")

    def test_model_failure_returns_502_and_saves_nothing(self):
        fake = FakeTable()
        ev = {"routeKey": "POST /chat", "body": json.dumps({"session_id": "a" * 20, "message": "hi"})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "step", side_effect=RuntimeError("boom")):
            r = handler.handler(ev, None)
        self.assertEqual(r["statusCode"], 502)
        self.assertEqual(fake.put_calls, 0)


class FeedbackApi(unittest.TestCase):
    SID = "session-feedback-0001"

    def _base_state(self):
        s = State()
        s.turns.append({"role": "user", "text": "I feel bored at home"})
        s.add("I feel bored at home", "user_reported", ["I feel bored at home"])
        s.add("user misses campus", "model_inferred", ["I feel bored at home"])
        s.add("invented guess", "model_inferred", ["not in text"])
        return s

    def test_explicit_feedback_confirms_without_calling_llm(self):
        fake = FakeTable()
        _seed_state(fake, self.SID, self._base_state(), version=1)
        ev = {"routeKey": "POST /feedback",
              "body": json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "confirm"})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "llm", side_effect=AssertionError("LLM must not be called")) as llm_mock:
            r = handler.handler(ev, None)
        self.assertEqual(r["statusCode"], 200)
        llm_mock.assert_not_called()
        body = json.loads(r["body"])
        c2 = next(c for c in body["state"]["claims"] if c["id"] == "C2")
        self.assertEqual(c2["status"], "user_confirmed")
        self.assertEqual(fake.items[self.SID]["version"], 2)

    def test_explicit_feedback_reject_propagates_to_dependents(self):
        fake = FakeTable()
        s = self._base_state()
        s.add("dependent guess", "model_inferred", ["I feel bored at home"], depends_on=["C2"])
        _seed_state(fake, self.SID, s, version=3)
        ev = {"routeKey": "POST /feedback",
              "body": json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "reject"})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "llm", side_effect=AssertionError("LLM must not be called")):
            r = handler.handler(ev, None)
        self.assertEqual(r["statusCode"], 200)
        claims = {c["id"]: c for c in json.loads(r["body"])["state"]["claims"]}
        self.assertEqual(claims["C2"]["status"], "superseded")
        self.assertEqual(claims["C4"]["status"], "needs_revalidation")
        self.assertEqual(claims["C3"]["status"], "unsupported")

    def test_feedback_rejects_invalid_decision_and_bad_body(self):
        fake = FakeTable()
        _seed_state(fake, self.SID, self._base_state(), version=1)
        for raw_body in (
            "{not json",
            json.dumps([]),
            json.dumps({"session_id": "short", "claim_id": "C2", "decision": "confirm"}),
            json.dumps({"session_id": self.SID, "claim_id": "", "decision": "confirm"}),
            json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "maybe"}),
            json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": 123}),
        ):
            ev = {"routeKey": "POST /feedback", "body": raw_body}
            with mock.patch.object(handler, "table", fake):
                r = handler.handler(ev, None)
            self.assertEqual(r["statusCode"], 400, raw_body)
        self.assertEqual(fake.put_calls, 0)

    def test_feedback_rejects_fact_unsupported_superseded_and_missing_claim_without_saving(self):
        fake = FakeTable()
        s = self._base_state()
        sup = s.add("old", "model_inferred", ["I feel bored at home"])
        s.correct(sup.id)
        _seed_state(fake, self.SID, s, version=2)
        cases = [
            ("C1", "confirm", 409),   # user_reported
            ("C1", "reject", 409),    # user_reported
            ("C3", "confirm", 409),   # unsupported
            ("C3", "reject", 409),    # unsupported
            (sup.id, "confirm", 409), # superseded
            (sup.id, "reject", 409),  # superseded
            ("C999", "confirm", 404), # missing claim
        ]
        with mock.patch.object(handler, "table", fake):
            for cid, dec, code in cases:
                ev = {"routeKey": "POST /feedback",
                      "body": json.dumps({"session_id": self.SID, "claim_id": cid, "decision": dec})}
                r = handler.handler(ev, None)
                self.assertEqual(r["statusCode"], code, (cid, dec))
        self.assertEqual(fake.put_calls, 0)

    def test_feedback_rejects_missing_and_expired_sessions_without_creating(self):
        fake = FakeTable()
        ev = {"routeKey": "POST /feedback",
              "body": json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "confirm"})}
        with mock.patch.object(handler, "table", fake):
            r_missing = handler.handler(ev, None)
        self.assertEqual(r_missing["statusCode"], 404)
        self.assertNotIn(self.SID, fake.items)

        _seed_state(fake, self.SID, self._base_state(), version=1, ttl_offset=-10)
        with mock.patch.object(handler, "table", fake):
            r_expired = handler.handler(ev, None)
        self.assertEqual(r_expired["statusCode"], 404)
        self.assertEqual(fake.put_calls, 0)

    def test_feedback_concurrent_stale_write_returns_409_and_preserves_newer_state(self):
        fake = FakeTable()
        initial = self._base_state()
        _seed_state(fake, self.SID, initial, version=1)

        # Simulate a concurrent writer advancing version from 1 -> 2 after load_record()
        newer = self._base_state()
        newer.correct("C2")
        stale_load = handler.load_record

        def racing_load(sid):
            res = stale_load(sid)
            _seed_state(fake, sid, newer, version=2)
            return res

        ev = {"routeKey": "POST /feedback",
              "body": json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "confirm"})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "load_record", side_effect=racing_load):
            r = handler.handler(ev, None)

        self.assertEqual(r["statusCode"], 409)
        stored = State.from_dict(json.loads(fake.items[self.SID]["state"]))
        self.assertEqual(fake.items[self.SID]["version"], 2)
        self.assertEqual(stored.claims["C2"].status, "superseded")

    def test_feedback_supports_legacy_session_without_version(self):
        fake = FakeTable()
        _seed_state(fake, self.SID, self._base_state(), version=None)
        ev = {"routeKey": "POST /feedback",
              "body": json.dumps({"session_id": self.SID, "claim_id": "C2", "decision": "confirm"})}
        with mock.patch.object(handler, "table", fake):
            r = handler.handler(ev, None)
        self.assertEqual(r["statusCode"], 200)
        self.assertEqual(fake.items[self.SID]["version"], 1)


class CameraCue(unittest.TestCase):
    VALID_B64 = "AAECAw=="  # tiny synthetic valid base64 bytes

    def _rek_with(self, emotions):
        rek = mock.MagicMock()
        rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": emotions}]}
        return rek

    def test_strong_sad_gives_cue(self):
        rek = self._rek_with([{"Type": "SAD", "Confidence": 52.4}, {"Type": "CALM", "Confidence": 30.0}])
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertEqual(handler.face_cue(self.VALID_B64), {"emotion": "sad", "confidence": 52})

    def test_weak_sad_below_45_gives_none(self):
        rek = self._rek_with([{"Type": "SAD", "Confidence": 40.0}, {"Type": "CALM", "Confidence": 10.0}])
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertIsNone(handler.face_cue(self.VALID_B64))

    def test_small_margin_sad_52_vs_confused_48_gives_none(self):
        rek = self._rek_with([{"Type": "SAD", "Confidence": 52.0}, {"Type": "CONFUSED", "Confidence": 48.0}])
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertIsNone(handler.face_cue(self.VALID_B64))

    def test_calm_on_top_gives_none(self):
        rek = self._rek_with([{"Type": "CALM", "Confidence": 80.0}, {"Type": "SAD", "Confidence": 10.0}])
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertIsNone(handler.face_cue(self.VALID_B64))

    def test_rekognition_error_gives_none(self):
        rek = mock.MagicMock()
        rek.detect_faces.side_effect = RuntimeError("rek failed")
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertIsNone(handler.face_cue(self.VALID_B64))

    def test_oversized_image_gives_none_without_calling_rekognition(self):
        rek = mock.MagicMock()
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertIsNone(handler.face_cue("A" * 400000))
        rek.detect_faces.assert_not_called()

    def test_non_string_and_invalid_base64_image_ignored_in_chat(self):
        fake = FakeTable()
        rek = mock.MagicMock()
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            return json.dumps({"risk": "none", "state": {"feeling_or_state": None, "reason_given": False},
                               "facts": [], "claims": []}) if "interpretation module" in system else "Hey there."
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            for idx, bad_img in enumerate((123, ["a"], {"x": 1}, "not-base64!!")):
                sid = f"cam-ignore-session-{idx:02d}"
                ev = {"routeKey": "POST /chat",
                      "body": json.dumps({"session_id": sid, "message": "hey", "image": bad_img})}
                r = handler.handler(ev, None)
                self.assertEqual(r["statusCode"], 200)
                body = json.loads(r["body"])
                self.assertIsNone(body["cue"])
                stored_raw = fake.items[sid]["state"]
                self.assertNotIn("not-base64", stored_raw)
        rek.detect_faces.assert_not_called()

    def test_camera_processing_outcomes_and_privacy(self):
        rek = mock.MagicMock()
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            self.assertEqual(handler.face_cue_with_status(None), (None, "no_image"))
            self.assertEqual(handler.face_cue_with_status("not-base64!!"), (None, "invalid_image"))
            self.assertEqual(handler.face_cue_with_status("A" * 400000), (None, "too_large"))
            rek.detect_faces.return_value = {"FaceDetails": []}
            self.assertEqual(handler.face_cue_with_status(self.VALID_B64), (None, "no_face"))
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [{"Type": "CALM", "Confidence": 90.0}]}]}
            self.assertEqual(handler.face_cue_with_status(self.VALID_B64), (None, "expression_not_selected"))
            rek.detect_faces.side_effect = RuntimeError("sensitive detail should not be logged")
            cue, status = handler.face_cue_with_status(self.VALID_B64)
            self.assertEqual((cue, status), (None, "analysis_failed"))

    def test_camera_failure_does_not_fail_chat_and_reports_status(self):
        fake = FakeTable()
        rek = mock.MagicMock()
        rek.detect_faces.side_effect = RuntimeError("service down")
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "greeting"}, "facts": [], "claims": []})
            return "Good to hear from you. How's your day going?"
        ev = {"routeKey": "POST /chat",
              "body": json.dumps({"session_id": "cam-fail-session-0001", "message": "hey", "image": self.VALID_B64})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r = handler.handler(ev, None)
        self.assertEqual(r["statusCode"], 200)
        body = json.loads(r["body"])
        self.assertIsNone(body["cue"])
        self.assertEqual(body["camera_status"], "analysis_failed")
        stored_raw = fake.items["cam-fail-session-0001"]["state"]
        self.assertNotIn(self.VALID_B64, stored_raw)

    def test_cue_used_and_hint_not_needed_statuses_without_persisting_emotion(self):
        fake = FakeTable()
        rek = self._rek_with([{"Type": "SAD", "Confidence": 62.0}, {"Type": "CALM", "Confidence": 20.0}])
        def llm_neutral(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "emotional", "feeling_or_state": None, "reason_given": False},
                                   "facts": [], "claims": []})
            return "The optional hint suggests you may look down, though it can be wrong. Are you feeling that way or something else?"
        ev1 = {"routeKey": "POST /chat",
               "body": json.dumps({"session_id": "cam-used-session-0001", "message": "not much going on", "image": self.VALID_B64})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=llm_neutral):
            r1 = handler.handler(ev1, None)
        b1 = json.loads(r1["body"])
        self.assertEqual(b1["action"], "camera_check")
        self.assertEqual(b1["camera_status"], "cue_supplied")
        self.assertEqual(b1["cue"], {"emotion": "sad", "confidence": 62})
        self.assertTrue(b1["camera_active"])
        self.assertEqual(b1["camera_state"], "cooldown")
        self.assertEqual(b1["camera_cooldown_remaining"], 5)
        ins1 = b1["camera_insights"]
        self.assertEqual(ins1["analysis_status"], "success")
        self.assertEqual(ins1["face_count"], "single")
        self.assertTrue(ins1["qualified"])
        self.assertFalse(ins1["included_in_analysis_prompt"])
        self.assertTrue(ins1["included_in_response_prompt"])
        self.assertEqual(ins1["reason"], "cue_supplied")
        self.assertEqual(ins1["expressions"], [{"label": "SAD", "confidence": 62.0}, {"label": "CALM", "confidence": 20.0}])
        raw1 = json.loads(fake.items["cam-used-session-0001"]["state"])
        full_state_str = json.dumps(raw1)
        self.assertTrue(raw1["cue_asked"])
        self.assertNotIn("sad", full_state_str.lower())
        self.assertNotIn("62", full_state_str)
        self.assertNotIn("camera_insights", full_state_str)
        self.assertNotIn(self.VALID_B64, full_state_str)
        self.assertIn("optional camera check-in", full_state_str.lower())

        # Second scenario: user already stated a feeling -> skipped_context_sufficient
        def llm_feeling(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False},
                                   "facts": ["I feel tired"], "claims": []})
            return "That sounds draining. What has your day been like?"
        ev2 = {"routeKey": "POST /chat",
               "body": json.dumps({"session_id": "cam-skip-session-0002", "message": "I feel tired", "image": self.VALID_B64})}
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=llm_feeling):
            r2 = handler.handler(ev2, None)
        b2 = json.loads(r2["body"])
        self.assertEqual(b2["action"], "explore")
        self.assertEqual(b2["camera_status"], "skipped_stated_feeling")
        self.assertIsNone(b2["cue"])
        self.assertTrue(b2["camera_active"])
        self.assertFalse(b2["camera_insights"]["included_in_response_prompt"])
        self.assertTrue(b2["camera_insights"]["qualified"])

    def test_happy_95_calm_96_low_conf_and_ambiguous_separated(self):
        rek = mock.MagicMock()
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            # HAPPY 95.34% -> success, single, top 3 rounded 1 decimal, NOT normalized to 100
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "HAPPY", "Confidence": 95.34},
                {"Type": "CALM", "Confidence": 2.16},
                {"Type": "SURPRISED", "Confidence": 1.05},
                {"Type": "SAD", "Confidence": 0.4},
            ]}]}
            cue, ins = handler.analyze_face_image(self.VALID_B64)
            self.assertIsNone(cue)
            self.assertEqual(ins["analysis_status"], "success")
            self.assertEqual(ins["reason"], "expression_not_selected")
            self.assertFalse(ins["qualified"])
            self.assertEqual(ins["expressions"], [
                {"label": "HAPPY", "confidence": 95.3},
                {"label": "CALM", "confidence": 2.2},
                {"label": "SURPRISED", "confidence": 1.1},
            ])
            # CALM 96% -> expression_not_selected (not low_confidence)
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "CALM", "Confidence": 96.0}, {"Type": "HAPPY", "Confidence": 2.0}]}]}
            _, ins_calm = handler.analyze_face_image(self.VALID_B64)
            self.assertEqual(ins_calm["reason"], "expression_not_selected")
            # SAD 40% -> low_confidence
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "SAD", "Confidence": 40.0}, {"Type": "CALM", "Confidence": 10.0}]}]}
            _, ins_low = handler.analyze_face_image(self.VALID_B64)
            self.assertEqual(ins_low["reason"], "low_confidence")
            self.assertEqual(ins_low["expressions"][0]["confidence"], 40.0)
            # CONFUSED 47%, SAD 44% -> ambiguous_expression
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "CONFUSED", "Confidence": 47.0}, {"Type": "SAD", "Confidence": 44.0}]}]}
            _, ins_amb = handler.analyze_face_image(self.VALID_B64)
            self.assertEqual(ins_amb["reason"], "ambiguous_expression")
            # Failed analysis -> zero misleading percentages
            rek.detect_faces.side_effect = RuntimeError("down")
            _, ins_fail = handler.analyze_face_image(self.VALID_B64)
            self.assertEqual(ins_fail["analysis_status"], "failed")
            self.assertEqual(ins_fail["reason"], "analysis_failed")
            self.assertEqual(ins_fail["expressions"], [])

    def test_multiple_faces_returns_no_predictions_or_cue(self):
        rek = mock.MagicMock()
        rek.detect_faces.return_value = {"FaceDetails": [
            {"Emotions": [{"Type": "CALM", "Confidence": 90.0}]},
            {"Emotions": [{"Type": "SAD", "Confidence": 95.0}]},
        ]}
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            cue, ins = handler.analyze_face_image(self.VALID_B64)
        self.assertIsNone(cue)
        self.assertEqual(ins["analysis_status"], "success")
        self.assertEqual(ins["face_count"], "multiple")
        self.assertEqual(ins["expressions"], [])
        self.assertFalse(ins["qualified"])
        self.assertEqual(ins["reason"], "multiple_faces")

    def test_camera_rejection_cooldown_disabled_and_safety_skip_rekognition(self):
        fake = FakeTable()
        rek = mock.MagicMock()
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "emotional"}, "facts": [], "claims": []})
            return "I'm here."

        # 1) Rejected session skips Rekognition
        st_rej = State(); st_rej.cue_rejected = True
        _seed_state(fake, "cam-rej-session-0001", st_rej)
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r1 = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-rej-session-0001", "message": "hey", "image": self.VALID_B64})}, None)
        b1 = json.loads(r1["body"])
        self.assertEqual(b1["camera_status"], "skipped_user_rejected")
        self.assertFalse(b1["camera_active"])
        self.assertEqual(b1["camera_insights"]["expressions"], [])

        # 2) Cooldown session skips Rekognition, keeps camera toggle available
        st_cool = State(); st_cool.cue_asked = True; st_cool.last_camera_check_turn = 1
        st_cool.turns.append({"role": "user", "text": "hi"})
        _seed_state(fake, "cam-cool-session-0002", st_cool)
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r2 = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-cool-session-0002", "message": "hey", "image": self.VALID_B64})}, None)
        b2 = json.loads(r2["body"])
        self.assertEqual(b2["camera_status"], "skipped_cooldown")
        self.assertTrue(b2["camera_active"])
        self.assertEqual(b2["camera_state"], "cooldown")
        self.assertEqual(b2["camera_cooldown_remaining"], 4)

        # 3) Disabled camera skips Rekognition even if image field is sent
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r3 = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-off-session-0003", "message": "hey", "camera_enabled": False, "image": self.VALID_B64})}, None)
        self.assertEqual(json.loads(r3["body"])["camera_status"], "disabled")

        # 4) Deterministic safety message skips Rekognition
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r4 = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-safe-session-0004", "message": "I can't breathe", "image": self.VALID_B64})}, None)
        b4 = json.loads(r4["body"])
        self.assertEqual(b4["action"], "safety")
        self.assertEqual(b4["camera_status"], "skipped_safety")
        rek.detect_faces.assert_not_called()

    def test_camera_logs_contain_no_labels_scores_or_images(self):
        import io, contextlib
        fake = FakeTable()
        rek = self._rek_with([{"Type": "HAPPY", "Confidence": 91.7}, {"Type": "CALM", "Confidence": 5.3}])
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "emotional"}, "facts": [], "claims": []})
            return "Hello."
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
             mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-log-session-0001", "message": "hi there", "image": self.VALID_B64})}, None)
        self.assertEqual(r["statusCode"], 200)
        logs = buf.getvalue()
        self.assertIn("CAMERA_OUTCOME expression_not_selected", logs)
        for forbidden in ("HAPPY", "happy", "91.7", "CALM", "5.3", self.VALID_B64):
            self.assertNotIn(forbidden, logs)
            self.assertNotIn(forbidden, fake.items["cam-log-session-0001"]["state"])

    def test_invalid_missing_nonfinite_out_of_range_confidence_rejected(self):
        rek = mock.MagicMock()
        with mock.patch.object(handler, "_rekognition", return_value=rek):
            bad_entries_sets = [
                [{"Type": "SAD"}],                             # missing Confidence
                [{"Type": "SAD", "Confidence": None}],         # None Confidence
                [{"Type": "SAD", "Confidence": "80.0"}],       # string Confidence
                [{"Type": "SAD", "Confidence": True}],         # boolean Confidence
                [{"Type": "SAD", "Confidence": float("nan")}], # NaN
                [{"Type": "SAD", "Confidence": float("inf")}], # +Inf
                [{"Type": "SAD", "Confidence": -5.0}],         # < 0
                [{"Type": "SAD", "Confidence": 105.0}],        # > 100
                [{"Type": "   ", "Confidence": 80.0}],         # blank Type
                [{"Type": 123, "Confidence": 80.0}],           # non-string Type
                [],                                            # empty list
            ]
            for bad in bad_entries_sets:
                rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": bad}]}
                cue, ins = handler.analyze_face_image(self.VALID_B64)
                self.assertIsNone(cue, repr(bad))
                self.assertEqual(ins["analysis_status"], "failed", repr(bad))
                self.assertEqual(ins["reason"], "analysis_failed", repr(bad))
                self.assertEqual(ins["expressions"], [], repr(bad))

            # Mixed valid + invalid: keeps only valid entries without fabricating 0%
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "SAD"},
                {"Type": "CALM", "Confidence": True},
                {"Type": "ANGRY", "Confidence": 82.4},
                {"Type": "FEAR", "Confidence": 10.2},
                {"Type": "HAPPY", "Confidence": 120.0},
            ]}]}
            cue, ins = handler.analyze_face_image(self.VALID_B64)
            self.assertEqual(cue, {"emotion": "angry", "confidence": 82})
            self.assertEqual(ins["analysis_status"], "success")
            self.assertEqual(ins["expressions"], [
                {"label": "ANGRY", "confidence": 82.4},
                {"label": "FEAR", "confidence": 10.2},
            ])

    def test_malformed_camera_enabled_rejected_with_400(self):
        fake = FakeTable()
        rek = mock.MagicMock()
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek):
            for bad_flag in ("false", "true", 0, 1, [], {}):
                r = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                    {"session_id": "cam-badflag-000001", "message": "hey", "camera_enabled": bad_flag})}, None)
                self.assertEqual(r["statusCode"], 400, repr(bad_flag))
        rek.detect_faces.assert_not_called()

    def test_exact_four_turn_browser_scenario_sad_92_6_triggers_camera_check(self):
        fake = FakeTable()
        sid = "cam-browser-repro-0001"
        rek = self._rek_with([
            {"Type": "SAD", "Confidence": 92.6},
            {"Type": "CALM", "Confidence": 17.5},
            {"Type": "CONFUSED", "Confidence": 9.8},
        ])
        turns = [
            ("hi", {"state": {"intent": "greeting"}, "facts": [], "claims": []}),
            ("tired", {"state": {"intent": "emotional", "feeling_or_state": "tired", "reason_given": False},
                       "facts": ["tired"], "claims": [{"claim": "Feeling tired or fatigued", "evidence": ["tired"],
                                                       "ambiguity": "low", "stakes": "low"}]}),
            ("physical exhaustion", {"correction": {"target_id": "C2", "kind": "refinement"},
                                     "state": {"intent": "emotional", "feeling_or_state": "exhaustion", "reason_given": True},
                                     "facts": ["physical exhaustion"],
                                     "claims": [{"claim": "Physical tiredness or exhaustion",
                                                 "evidence": ["physical exhaustion"],
                                                 "ambiguity": "low", "stakes": "low"}]}),
            ("nothing bro", {"state": {"intent": "minimal_ambiguous"}, "facts": ["nothing bro"], "claims": []}),
        ]
        it = iter(turns)
        seen_respond = []
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps(current_analysis[0])
            seen_respond.append(user)
            return "That's okay. I might be reading your expression wrong, but you seem a little down. Anything on your mind? No pressure either way."

        last_body = None
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            for idx, (msg, ana) in enumerate(it):
                current_analysis = [ana]
                payload = {"session_id": sid, "message": msg, "camera_enabled": True}
                # First 3 turns simulate non-qualifying frames; turn 4 returns SAD 92.6% / CALM 17.5%
                if idx < 3:
                    rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [{"Type": "CALM", "Confidence": 85.0}]}]}
                else:
                    rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                        {"Type": "SAD", "Confidence": 92.6},
                        {"Type": "CALM", "Confidence": 17.5},
                        {"Type": "CONFUSED", "Confidence": 9.8},
                    ]}]}
                payload["image"] = self.VALID_B64
                r = handler.handler({"routeKey": "POST /chat", "body": json.dumps(payload)}, None)
                self.assertEqual(r["statusCode"], 200)
                last_body = json.loads(r["body"])

        self.assertEqual(last_body["action"], "camera_check")
        self.assertEqual(last_body["camera_status"], "cue_supplied")
        self.assertTrue(last_body["camera_insights"]["included_in_response_prompt"])
        self.assertFalse(last_body["camera_insights"]["included_in_analysis_prompt"])
        self.assertTrue(last_body["camera_active"])
        self.assertEqual(last_body["camera_state"], "cooldown")
        self.assertEqual(last_body["camera_cooldown_remaining"], 5)
        self.assertEqual(last_body["camera_insights"]["expressions"], [
            {"label": "SAD", "confidence": 92.6},
            {"label": "CALM", "confidence": 17.5},
            {"label": "CONFUSED", "confidence": 9.8},
        ])
        self.assertIn("Camera hint (unreliable, may be wrong): the person's face may look sad.", seen_respond[-1])
        stored = fake.items[sid]["state"]
        self.assertNotIn("sad", stored.lower())
        self.assertNotIn("92.6", stored)
        self.assertNotIn(self.VALID_B64, stored)
        self.assertEqual(last_body["state"]["metrics"]["corrections"], 0)

        # Turn 5 after camera_check: Rekognition must NOT be called again during cooldown
        rek.detect_faces.reset_mock()
        current_analysis = [{"state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": []}]
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r5 = handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": sid, "message": "ok", "camera_enabled": True, "image": self.VALID_B64})}, None)
        b5 = json.loads(r5["body"])
        self.assertEqual(b5["camera_status"], "skipped_cooldown")
        self.assertEqual(b5["camera_cooldown_remaining"], 4)
        self.assertTrue(b5["camera_active"])
        rek.detect_faces.assert_not_called()

    def test_five_message_camera_cooldown_re_eligibility_and_disable_during_cooldown(self):
        fake = FakeTable()
        sid = "cam-cooldown-five-0001"
        rek = self._rek_with([{"Type": "SAD", "Confidence": 92.0}, {"Type": "CALM", "Confidence": 5.0}])
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                newest = user.split("Newest user message:\n")[-1].strip()
                if newest == "hi":
                    intent = "greeting"
                elif newest.startswith("turn "):
                    intent = "casual"
                else:
                    intent = "minimal_ambiguous"
                return json.dumps({"state": {"intent": intent}, "facts": [], "claims": []})
            return "I might be reading your expression wrong, but you seem a little down. Want to talk or switch topics?"

        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            # Turn 1: greeting (no check-in)
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [{"Type": "CALM", "Confidence": 85.0}]}]}
            handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": sid, "message": "hi", "camera_enabled": True, "image": self.VALID_B64})}, None)

            # Turn 2: camera_check fires (cooldown starts for turns 3-7)
            rek.detect_faces.return_value = {"FaceDetails": [{"Emotions": [
                {"Type": "SAD", "Confidence": 92.0}, {"Type": "CALM", "Confidence": 5.0}]}]}
            r2 = json.loads(handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": sid, "message": "nothing bro", "camera_enabled": True, "image": self.VALID_B64})}, None)["body"])
            self.assertEqual(r2["action"], "camera_check")
            self.assertEqual(r2["camera_cooldown_remaining"], 5)
            self.assertEqual(r2["camera_state"], "cooldown")
            self.assertTrue(r2["camera_active"])

            # Turns 3-7: zero Rekognition calls; turn 5 tests disabling camera during cooldown
            rek.detect_faces.reset_mock()
            for t_num in range(3, 8):
                cam_on = (t_num != 5)
                payload = {"session_id": sid, "message": f"turn {t_num}", "camera_enabled": cam_on, "image": self.VALID_B64}
                r = json.loads(handler.handler({"routeKey": "POST /chat", "body": json.dumps(payload)}, None)["body"])
                self.assertNotEqual(r["action"], "camera_check", f"turn {t_num}")
                expected_status = "disabled" if not cam_on else "skipped_cooldown"
                self.assertEqual(r["camera_status"], expected_status, f"turn {t_num}")
                self.assertEqual(r["camera_cooldown_remaining"], 8 - t_num - 1, f"turn {t_num}")
            rek.detect_faces.assert_not_called()

            # Turn 8: eligible again!
            r8 = json.loads(handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": sid, "message": "nothing much", "camera_enabled": True, "image": self.VALID_B64})}, None)["body"])
            self.assertEqual(r8["action"], "camera_check")
            self.assertEqual(r8["camera_status"], "cue_supplied")
            self.assertEqual(r8["camera_cooldown_remaining"], 5)
            self.assertEqual(rek.detect_faces.call_count, 1)
            stored = fake.items[sid]["state"]
            self.assertNotIn("sad", stored.lower())
            self.assertNotIn("92", stored)
            self.assertNotIn(self.VALID_B64, stored)

            # Forget resets session completely
            handler.handler({"routeKey": "DELETE /session", "body": json.dumps({"session_id": sid})}, None)
            self.assertNotIn(sid, fake.items)
            r_fresh = json.loads(handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": sid, "message": "hi", "camera_enabled": False})}, None)["body"])
            self.assertEqual(r_fresh["camera_state"], "active")
            self.assertEqual(r_fresh["camera_cooldown_remaining"], 0)

    def test_rejection_persists_past_cooldown_and_legacy_cue_asked_deserializes(self):
        fake = FakeTable()
        rek = mock.MagicMock()
        def fake_llm(system, user, max_tokens=700, temperature=0.2):
            if "interpretation module" in system:
                return json.dumps({"state": {"intent": "minimal_ambiguous"}, "facts": [], "claims": []})
            return "Here for you."

        # Explicit rejection remains active even after 10 user turns
        st_rej = State(); st_rej.cue_rejected = True
        st_rej.turns = [{"role": "user", "text": f"m{i}"} for i in range(10)]
        _seed_state(fake, "cam-rej-persist-0001", st_rej)
        with mock.patch.object(handler, "table", fake), \
             mock.patch.object(handler, "_rekognition", return_value=rek), \
             mock.patch.object(handler, "llm", side_effect=fake_llm):
            r = json.loads(handler.handler({"routeKey": "POST /chat", "body": json.dumps(
                {"session_id": "cam-rej-persist-0001", "message": "nothing", "camera_enabled": True, "image": self.VALID_B64})}, None)["body"])
        self.assertEqual(r["camera_status"], "skipped_user_rejected")
        self.assertEqual(r["camera_state"], "rejected")
        self.assertFalse(r["camera_active"])
        rek.detect_faces.assert_not_called()

        # Legacy state dict with cue_asked=True and no last_camera_check_turn stays safe on load
        legacy = {
            "turns": [
                {"role": "user", "text": "hi"},
                {"role": "assistant", "text": "Hey!", "action": "greeting"},
                {"role": "user", "text": "nothing"},
                {"role": "assistant", "text": "check", "action": "camera_check"},
                {"role": "user", "text": "ok"},
            ],
            "claims": {}, "counter": 0, "last_asked": 2,
            "metrics": {"inferred": 0, "unsupported": 0, "corrections": 0, "questions": 1},
            "cue_asked": True,
        }
        s_leg = State.from_dict(legacy)
        self.assertEqual(s_leg.last_camera_check_turn, 2)

if __name__ == "__main__":
    unittest.main()
