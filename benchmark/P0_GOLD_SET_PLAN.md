# Vietnamese Meeting Gold Set — plan

## Data target
- 4–6 h real meeting audio, 10–15 meetings.
- 25–35 distinct speakers, 2–12 per meeting.
- At least 2 meetings >60 min.
- At least 3 microphone classes: laptop built-in, USB/headset, conference speakerphone.
- Accents: North, Central, South.
- ≥30% recordings with natural overlap; ≥30% with Vietnamese–English code-switching.
- All groups include person names, numbers, dates, project terms.

## Annotation
- Verbatim transcript with word timestamps; preserve code-switching.
- Speaker turns with stable meeting-local IDs; mark overlap regions.
- Entity table: person/organization/project/term/number/date/version.
- Decisions/action items: task, owner, deadline, evidence timestamp, status.
- Double annotation for ≥20% audio; adjudication for disagreements.

## Split
- Split by meeting and speaker, never random segments.
- Development: threshold/glossary tuning.
- Validation: model selection.
- Test holdout: untouched until final decision.

## Acceptance metrics
- DER (collar 0 and 0.25), WDER, tcpWER/cpWER.
- N-WER, O-WER, CER, critical entity precision/recall.
- Speaker attribution, re-entry recall, false merge/split.
- Action-item F1, owner accuracy, deadline accuracy, summary faithfulness.
