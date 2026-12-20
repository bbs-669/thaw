# Thaw

**An AI that asks before it assumes.** Built by Team Tech Titans for AWS × WeMakeDevs Winter Hacks.

A student home for winter break might type “I’m tired” after exams. Thaw helps them talk through what that means in English, Tamil or Tanglish. The Insights panel separates their words from the model’s guesses, shows the evidence and lets them correct a guess. Thaw is a self-reflection prototype and does not diagnose conditions.

## Try it

Open the [web app](https://thaw.amplify.app/) or use the local instructions below. Use fictional examples and avoid personal information. The browser sends messages to the configured Thaw service on AWS, which uses Gemini. No watch or camera is required for chat.

1. Try “I’m tired” and “I didn’t sleep well yesterday.” Check which details Thaw quotes and correct a guess if it makes one.
2. In Insights, choose **Try sample readings**, select **Sleep**, enable the one-message option and send “I feel tired today.” Check that sharing switches off. The browser uses a local example for sample mode.
3. Optional camera check-ins use one snapshot on eligible sends. A camera check-in pauses snapshots for five messages. Use only your own face.
4. **Forget conversation** clears the chat and detaches the watch in that tab. Delete a real watch pairing separately before leaving if you want to remove it.

## Run locally

Run this from the repository root with Python 3.12.

    python -m http.server 8080 --bind 127.0.0.1

Open http://127.0.0.1:8080/ in a browser. The frontend is a standalone HTML file with embedded assets. Chat requires the existing AWS backend. For authenticated watch use, run the dedicated watch deployment described in [SETUP.md](SETUP.md). Never publish pairing keys. AWS and Gemini usage may incur charges.

## How it works

![Architecture](docs/Thaw-Architecture.png)

API Gateway routes messages to Lambda. Gemini proposes an interpretation. The Python Verified Understanding Loop checks the evidence, applies conversation rules and coordinates the reply. DynamoDB stores session context and corrections. Optional Amazon Rekognition hints can shape a check-in. Thaw excludes photo bytes and expression scores from chat memory.

The separate watch service uses API Gateway, Lambda and DynamoDB. A paired client polls for pending jobs and uploads a snapshot with an idempotency key. The service keeps the latest summary. For an opted-in sleep or steps note, Gemini can choose a phrase without seeing the numerical value. The browser adds the reading. A snapshot can contain older measurements.

The watch footage shows an earlier Bip 6 sync. The application demo uses sample readings. A full physical-watch run against this release is still pending. The Zepp device app is separate. The web and watch release here uses the deployed chat API. The original chat implementation belongs in the backend directory when synced from the team checkout.

## Tests

    python -m pip install boto3 "moto[dynamodb]" playwright
    python -m playwright install chromium
    python -m unittest test_bridge test_context
    python check_sample.py
    python check_ui.py

The browser tests mock chat. The watch tests use local AWS mocks. The optional simulator in SETUP.md exercises the AWS watch bridge using temporary synthetic credentials.

## Credits

Team Tech Titans used Antigravity, ChatGPT and Codex for coding, debugging, tests and presentation support. Gemini is the runtime language model. The bundled Nunito font includes its SIL Open Font License in index.html.
