# Thaw watch notes v0.3
Extract to a new folder. Stop the previous simulator first with Ctrl+C. For the AWS bridge test, run from the new folder with the same boto3 profile used for v0.2.

    python deploy.py deploy
    python simulator.py

This updates the tagged thaw-zepp-ondemand AWS stack in us-east-1, adds POST /health/context, grants the watch Lambda permission to read /thaw/gemini-key from SSM and conditionally update its own DynamoDB pairing records. It replaces that stack's web page. Existing chat stack, pairing table, watch endpoints and Amplify deployment are left in place. AWS and Gemini usage may incur charges. Keep your v0.2 files for rollback. If you configured a separate Amplify origin it is preserved and the regenerated Amplify ZIP must be manually uploaded to update that site. Use the browser opened by simulator.py for this test.

## Try the AWS simulator
1. Click Refresh health metrics. Wait for a newly captured sample.
2. In Insights choose Sleep and enable Use watch context in conversation. Close Insights on a phone.
3. Send "I am tired today". The normal chat reply should appear first. Look under it for Sample data, 7 h 18 min, and the source of the extra note.
4. Without switching it on again, send another message. No new note should appear. Try Steps with "I walked a lot today" after five seconds. Try Turn off before sending to cancel.
5. End demo & delete pairing or Ctrl+C stops the temporary simulator. No watch is required.

## Boundaries
The new note is separate from the main conversation. Neither chat requests nor the saved chat ledger receive watch data. The watch service gets the pairing key, snapshot ID, topic, selected metric name and whether a question is appropriate. It retrieves the current record and checks consent, scope, age and availability. It sends only a fixed topic, metric name and two fixed options to Gemini. Gemini selects a phrase, without receiving the number, identifiers, user text or sensor history in this extra call. Thaw inserts the reading locally. A Local template label means model selection was unavailable. A failed context request leaves chat intact. The existing chat service still processes ordinary user messages as before.

Sleep and steps only. The opt-in resets after one send, on refresh, on deletion, on page exit and on expiry. A snapshot must be less than 15 minutes old, but individual measurements may predate it. Notes clear from the screen on refresh, expiry or disconnection. The one-reply option can be turned off before send. Only relevant English and some Tamil/Tanglish messages match the heuristic. Off-topic, explicit refusals, safety, camera checks and unclear routing can skip a note. No diagnosis or inference of mood from measurements. The browser controls conversational eligibility. It is not a clinical safety control. Existing v0.2 summaries require refresh.

## Real watch
Use the printed web URL and a valid v0.2 pairing or run python deploy.py pair for separate 24-hour credentials. Keep both keys private. Disconnect & delete pairing removes the pairing, watch summary and pending job. Forget conversation clears the chat and detaches watch access in that tab. Revocation is also available with python deploy.py revoke --id PAIRING_ID. Do not run remove unless intentionally deleting the whole watch stack.

## Checking
Run python -m unittest test_bridge test_context with boto3 and moto[dynamodb] installed. These are local tests. The deploy command also checks one synthetic sleep note and prints its source. To verify the new service live, use the simulator steps above and check for Gemini selection vs Local template. Return to version 0.2 by running python deploy.py deploy from your original v0.2 folder with your earlier --origin setting if applicable.
