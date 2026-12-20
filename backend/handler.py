"""AWS Lambda behind API Gateway (HTTP API). State in DynamoDB. Model: Gemini API (key in SSM) or Amazon Bedrock."""
import base64
import json
import math
import os
import re
import time
import traceback
import urllib.request
import urllib.error

import boto3

from vul.engine import camera_cooldown_remaining, detect_deterministic_risk, step
from vul.state import State

table = boto3.resource("dynamodb").Table(os.environ["TABLE"])
bedrock = boto3.client("bedrock-runtime")
SID = re.compile(r"^[A-Za-z0-9-]{16,64}$")
_key = None
_rek = None
CUE_EMOTIONS = {"SAD", "ANGRY", "FEAR", "CONFUSED"}


def _rekognition():
    global _rek
    if _rek is None:
        _rek = boto3.client("rekognition")
    return _rek


def _empty_insights(analysis_status, reason, face_count="unknown"):
    return {
        "analysis_status": analysis_status,
        "face_count": face_count,
        "expressions": [],
        "qualified": False,
        "included_in_analysis_prompt": False,
        "included_in_response_prompt": False,
        "reason": reason,
    }


def analyze_face_image(image_b64, camera_enabled=True):
    """Separates visual expression detection from conversational qualification.
    Returns (cue_dict_or_none, camera_insights_dict). Never logs or persists labels, scores, or images.
    """
    if camera_enabled is False:
        return None, _empty_insights("skipped", "disabled")
    if image_b64 is None:
        return None, _empty_insights("skipped", "no_image")
    if not isinstance(image_b64, str) or not image_b64:
        return None, _empty_insights("failed", "invalid_image")
    if len(image_b64) > 300000:
        return None, _empty_insights("failed", "too_large")
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except Exception:
        return None, _empty_insights("failed", "invalid_image")
    if not raw:
        return None, _empty_insights("failed", "invalid_image")
    try:
        resp = _rekognition().detect_faces(Image={"Bytes": raw}, Attributes=["ALL"])
    except Exception as e:
        print("CAMERA_OUTCOME", "analysis_failed", type(e).__name__)
        return None, _empty_insights("failed", "analysis_failed")
    try:
        faces = resp.get("FaceDetails") or []
        if not faces:
            return None, _empty_insights("success", "no_face", face_count="none")
        if len(faces) > 1:
            return None, _empty_insights("success", "multiple_faces", face_count="multiple")
        valid_emotions = []
        for e in (faces[0].get("Emotions") or []):
            if not isinstance(e, dict):
                continue
            label = e.get("Type")
            conf = e.get("Confidence")
            if not isinstance(label, str) or not label.strip():
                continue
            if not isinstance(conf, (int, float)) or isinstance(conf, bool):
                continue
            conf_f = float(conf)
            if not math.isfinite(conf_f) or conf_f < 0.0 or conf_f > 100.0:
                continue
            valid_emotions.append((label.strip().upper(), conf_f))
        if not valid_emotions:
            return None, _empty_insights("failed", "analysis_failed", face_count="single")
        valid_emotions.sort(key=lambda item: item[1], reverse=True)
        top3 = [{"label": lbl, "confidence": round(val, 1)} for lbl, val in valid_emotions[:3]]
        top_type, top_conf = valid_emotions[0]
        second_conf = valid_emotions[1][1] if len(valid_emotions) > 1 else 0.0
        if top_conf < 45:
            reason = "low_confidence"
            cue = None
            qualified = False
        elif (top_conf - second_conf) < 10:
            reason = "ambiguous_expression"
            cue = None
            qualified = False
        elif top_type not in CUE_EMOTIONS:
            reason = "expression_not_selected"
            cue = None
            qualified = False
        else:
            reason = "cue_ready"
            cue = {"emotion": top_type.lower(), "confidence": int(round(top_conf))}
            qualified = True
        return cue, {
            "analysis_status": "success",
            "face_count": "single",
            "expressions": top3,
            "qualified": qualified,
            "included_in_analysis_prompt": False,
            "included_in_response_prompt": False,
            "reason": reason,
        }
    except Exception as e:
        print("CAMERA_OUTCOME", "analysis_failed", type(e).__name__)
        return None, _empty_insights("failed", "analysis_failed")


def face_cue_with_status(image_b64):
    """Returns (cue_dict_or_none, safe_outcome_code). Never logs or stores image, scores, or labels."""
    cue, insights = analyze_face_image(image_b64)
    return cue, insights["reason"]


def face_cue(image_b64):
    """Backwards-compatible helper returning only the cue dict or None."""
    cue, _status = face_cue_with_status(image_b64)
    return cue


def llm_bedrock(system, user, max_tokens, temperature=0.2):
    r = bedrock.converse(modelId=os.environ["MODEL_ID"], system=[{"text": system}],
                         messages=[{"role": "user", "content": [{"text": user}]}],
                         inferenceConfig={"maxTokens": max_tokens, "temperature": temperature})
    return r["output"]["message"]["content"][0]["text"]


def _gemini_key():
    """API key lives in SSM Parameter Store (SecureString), never in code or the template."""
    global _key
    if _key is None:
        ssm = boto3.client("ssm")
        _key = ssm.get_parameter(Name=os.environ["GEMINI_KEY_PARAM"], WithDecryption=True)["Parameter"]["Value"]
    return _key


def llm_gemini(system, user, max_tokens, temperature=0.2):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{os.environ['GEMINI_MODEL']}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max(max_tokens, 1024)}}
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "x-goog-api-key": _gemini_key()})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            print("GEMINI_HTTP_ERROR", e.code, "model=", os.environ["GEMINI_MODEL"])
            if e.code in (429, 503) and attempt == 1:
                time.sleep(1.5)
                continue
            raise
        except (TimeoutError, urllib.error.URLError) as e:
            print("GEMINI_NETWORK_ERROR", type(e).__name__, "model=", os.environ["GEMINI_MODEL"])
            if attempt == 1:
                continue
            raise
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("empty model candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    if not text:
        raise ValueError("empty model text")
    return text


def llm(system, user, max_tokens=700, temperature=0.2):
    if os.environ.get("LLM_PROVIDER", "bedrock") == "gemini":
        return llm_gemini(system, user, max_tokens, temperature=temperature)
    return llm_bedrock(system, user, max_tokens, temperature=temperature)


def _is_conditional_check_failed(err):
    resp = getattr(err, "response", None)
    return isinstance(resp, dict) and resp.get("Error", {}).get("Code") == "ConditionalCheckFailedException"


def load_record(sid):
    """Returns (state, version, exists, ttl). Legacy items without 'version' return version=None."""
    item = table.get_item(Key={"pk": sid}).get("Item")
    if not item:
        return State(), None, False, None
    raw_ttl = item.get("ttl")
    ttl = int(raw_ttl) if raw_ttl is not None else None
    if ttl is not None and ttl <= int(time.time()):
        return State(), None, False, None
    raw_ver = item.get("version")
    version = int(raw_ver) if raw_ver is not None else None
    return State.from_dict(json.loads(item["state"])), version, True, ttl


def load(sid):
    state, _ver, _exists, _ttl = load_record(sid)
    return state


def save(sid, state, expected_version=None, exists=False, require_exists=False, ttl=None):
    next_version = 1 if expected_version is None else expected_version + 1
    item = {
        "pk": sid,
        "state": json.dumps(state.to_dict()),
        "ttl": int(time.time()) + 86400 if ttl is None else ttl,
        "version": next_version,
    }
    kwargs = {"Item": item}
    if require_exists or exists:
        if expected_version is None:
            kwargs["ConditionExpression"] = "attribute_exists(pk) AND attribute_not_exists(#v)"
            kwargs["ExpressionAttributeNames"] = {"#v": "version"}
        else:
            kwargs["ConditionExpression"] = "attribute_exists(pk) AND #v = :expected"
            kwargs["ExpressionAttributeNames"] = {"#v": "version"}
            kwargs["ExpressionAttributeValues"] = {":expected": expected_version}
    else:
        kwargs["ConditionExpression"] = "attribute_not_exists(pk)"
    table.put_item(**kwargs)


def out(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def _parse_body(event):
    raw = event.get("body")
    if raw is None or raw == "":
        return {}, None
    if not isinstance(raw, str):
        return None, "invalid JSON body"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid JSON body"
    if not isinstance(parsed, dict):
        return None, "request body must be a JSON object"
    return parsed, None


def _handle_feedback(body):
    sid = body.get("session_id")
    if not isinstance(sid, str) or not SID.match(sid):
        return out(400, {"error": "invalid session_id"})
    claim_id = body.get("claim_id")
    if not isinstance(claim_id, str) or not claim_id.strip():
        return out(400, {"error": "invalid claim_id"})
    decision = body.get("decision")
    if not isinstance(decision, str) or decision not in ("confirm", "reject"):
        return out(400, {"error": "invalid decision"})
    state, version, exists, ttl = load_record(sid)
    if not exists:
        return out(404, {"error": "session not found or expired"})
    if claim_id not in state.claims:
        return out(404, {"error": "claim not found"})
    if decision == "confirm":
        if not state.confirm(claim_id):
            return out(409, {"error": "claim cannot be confirmed"})
    else:
        if state.correct(claim_id) is None:
            return out(409, {"error": "claim cannot be rejected"})
    try:
        save(sid, state, expected_version=version, exists=True, require_exists=True, ttl=ttl)
    except Exception as e:
        if _is_conditional_check_failed(e):
            return out(409, {"error": "session changed concurrently; please refresh and try again"})
        traceback.print_exc()
        return out(500, {"error": "could not save feedback"})
    return out(200, {"state": state.to_public(), "claim_id": claim_id, "decision": decision})


def handler(event, _ctx):
    route = event["routeKey"]
    body, err = _parse_body(event)
    if err:
        return out(400, {"error": err})
    if route == "POST /feedback":
        return _handle_feedback(body)
    sid = body.get("session_id")
    if sid is None or sid == "":
        sid = (event.get("queryStringParameters") or {}).get("session_id", "")
    if not isinstance(sid, str) or not SID.match(sid):
        return out(400, {"error": "invalid session_id"})
    if route == "DELETE /session":
        table.delete_item(Key={"pk": sid})
        return out(200, {"deleted": True})
    if route == "GET /state":
        return out(200, load(sid).to_public())
    raw_msg = body.get("message")
    if not isinstance(raw_msg, str):
        return out(400, {"error": "empty message"})
    msg = raw_msg.strip()[:1000]
    if not msg:
        return out(400, {"error": "empty message"})
    raw_cam_enabled = body.get("camera_enabled")
    if "camera_enabled" in body and raw_cam_enabled is not None and not isinstance(raw_cam_enabled, bool):
        return out(400, {"error": "invalid camera_enabled"})
    state, version, exists, _ttl = load_record(sid)
    camera_enabled = raw_cam_enabled
    has_image_key = "image" in body and body.get("image") is not None
    next_user_turn = state.user_turns() + 1
    pre_cooldown = camera_cooldown_remaining(state.last_camera_check_turn, next_user_turn)
    if camera_enabled is False:
        cue, insights = None, _empty_insights("skipped", "disabled")
    elif state.cue_rejected and (has_image_key or camera_enabled is True):
        cue, insights = None, _empty_insights("skipped", "skipped_user_rejected")
    elif pre_cooldown > 0 and (has_image_key or camera_enabled is True):
        cue, insights = None, _empty_insights("skipped", "skipped_cooldown")
    elif not has_image_key:
        cue, insights = None, _empty_insights("skipped", "no_image")
    elif detect_deterministic_risk(msg) is not None:
        cue, insights = None, _empty_insights("skipped", "skipped_safety")
    else:
        cue, insights = analyze_face_image(body.get("image"), camera_enabled=True)
    cue_margin = 0.0
    if isinstance(insights.get("expressions"), list) and insights["expressions"]:
        top_expr = insights["expressions"][0].get("confidence")
        second_expr = insights["expressions"][1].get("confidence") if len(insights["expressions"]) > 1 else 0.0
        if isinstance(top_expr, (int, float)) and isinstance(second_expr, (int, float)):
            cue_margin = float(top_expr) - float(second_expr)
    try:
        result = step(state, msg, llm, cue=cue, cue_margin=cue_margin)
    except Exception:
        traceback.print_exc()   # goes to CloudWatch; state is not saved on failure
        return out(502, {"error": "The language model could not be reached. Please try again."})
    cue_supplied = bool(result.pop("_cue_supplied", False))
    engine_skip_reason = result.pop("_camera_skip_reason", None)
    insights["included_in_analysis_prompt"] = False
    insights["included_in_response_prompt"] = cue_supplied
    if insights["qualified"]:
        if cue_supplied:
            insights["reason"] = "cue_supplied"
        elif engine_skip_reason:
            insights["reason"] = engine_skip_reason
        elif result.get("action") in ("safety", "safety_check"):
            insights["reason"] = "skipped_safety"
        elif state.cue_rejected:
            insights["reason"] = "skipped_user_rejected"
        elif pre_cooldown > 0:
            insights["reason"] = "skipped_cooldown"
        else:
            insights["reason"] = "skipped_context_sufficient"
    cam_status = insights["reason"]
    if cam_status not in ("no_image", "disabled"):
        print("CAMERA_OUTCOME", cam_status)
    post_cooldown = camera_cooldown_remaining(state.last_camera_check_turn, state.user_turns() + 1)
    if state.cue_rejected:
        cam_state = "rejected"
    elif post_cooldown > 0:
        cam_state = "cooldown"
    else:
        cam_state = "active"
    result["cue"] = cue if cue_supplied else None
    result["camera_status"] = cam_status
    result["camera_insights"] = insights
    result["camera_active"] = not state.cue_rejected
    result["camera_state"] = cam_state
    result["camera_cooldown_remaining"] = post_cooldown
    try:
        save(sid, state, expected_version=version, exists=exists)
    except Exception as e:
        if _is_conditional_check_failed(e):
            return out(409, {"error": "session changed concurrently; please try again"})
        traceback.print_exc()
        return out(500, {"error": "could not save session"})
    return out(200, result)
