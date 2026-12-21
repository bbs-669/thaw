# Thaw

**A self-reflection companion that checks its understanding with you.**

Built by Team Tech Titans for AWS × WeMakeDevs Winter Hacks 2026.

[Open the live application](https://thaw.amplify.app/)

Thaw offers a space to express feelings in English, Tamil or Tanglish. Its Verified Understanding Loop (VUL) keeps user-reported information, tentative interpretations and corrections distinct. Users can confirm or reject guesses. Optional facial-expression observations can shape a gentle check-in, and the user's words take priority.

## Try the app

- Start a conversation, for example "I had a tough day."
- Add context, such as "I didn't sleep well yesterday."
- Review and correct any guesses in the Insights panel.
- Optionally enable the camera. Thaw takes a snapshot on an eligible message and pauses hints for five messages after a camera-based check-in.
- Use Forget conversation to delete the chat session.

The camera is off by default. Thaw is a self-help demonstration and is not a diagnostic or treatment service. Avoid sharing personal or sensitive details.

## Architecture

| Component | Role |
| --- | --- |
| AWS Amplify | Hosts the responsive browser interface |
| Amazon API Gateway | HTTPS routes for chat, state, feedback and session deletion |
| AWS Lambda | Python conversation routing, evidence checks and response orchestration |
| Amazon DynamoDB | Conversation state, claims, corrections and cooldown metadata; session TTL is configured |
| Amazon Rekognition | Optional facial-expression observations; photos and expression scores are excluded from persisted chat memory |
| AWS Systems Manager Parameter Store | Stores the Gemini API credential outside the source code |
| Google Gemini | Text analysis and conversational response generation |

The SAM template defines the chat backend. It also supports configuring a Bedrock model as an alternative provider. The deployed demo uses Gemini.

## Run locally

Python 3.12 is recommended. From the repository root:

```sh
python -m http.server 8080 --directory frontend
```

Open http://localhost:8080. The frontend uses the deployed Thaw API. To deploy your own backend, configure an AWS account and the SecureString parameter `/thaw/gemini-key` using your own credential, then run `sam validate`, `sam build` and `sam deploy --guided`. Set the frontend API URL to your deployment's ApiUrl output. AWS and Gemini usage can incur costs.

## Tests

```sh
python -m unittest discover -s tests
```

81 tests passed on the stable release, including evidence grounding, correction behavior, safety routing and camera cooldown. These tests use mocks; they do not replace physical webcam verification.

## Watch integration

The separate [watch prototype](https://github.com/bbs-669/thaw/tree/watch-prototype) contains the optional watch API, sample-data demonstration and watch-context tests. The stable chat app can run independently. Earlier physical Bip 6 upload was tested separately; complete physical-watch verification of the integrated release remains pending.
