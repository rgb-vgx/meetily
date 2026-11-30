# Contributing

This fork contains the meeting-note web test service, not the Meetily desktop
application.

## Before you start

- Search existing issues/PRs in this fork before opening a new one.
- Keep changes focused on `tools/diar-web`, `tools/*-helper`, `benchmark/` or
  `running.sh`.
- Do not add desktop/Tauri code back.
- Use synthetic or redacted audio/transcripts in tests and PRs.

## Checks

```bash
python3 -m unittest tools/diar-web/test_global_recluster.py tools/diar-web/test_llm_enrich.py -v
python3 -m py_compile tools/diar-web/server.py tools/diar-web/global_recluster.py tools/diar-web/llm_enrich.py
bash -n running.sh tools/diar-web/run.sh
```

For behavior changes, run the service and exercise the changed path. Report
what ran, on which platform, with which models, and what remains untested.

## Privacy

Never commit recordings, transcripts, voiceprints, credentials or `.env`
files. For company data, use an internal LLM endpoint.
