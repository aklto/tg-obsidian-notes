# Security policy

## Reporting a vulnerability

Please report security issues privately, through GitHub's **Security → Report a
vulnerability** on this repository, rather than in a public issue. That includes
anything that would expose a bot token, an API key, or the contents of someone's
notes.

You should get a first response within a week. There is no bounty; this is a personal
project.

## What this software touches

Running this bot means handing it:

- a Telegram bot token, which is full control of the bot account;
- an OpenAI API key, which is billable;
- write access to the git repository holding your notes;
- the content of every message you send it, which is usually the most private thing
  in the list.

Consequences worth knowing before you deploy:

- **Access control is a list of chat ids.** `ALLOWED_CHAT_IDS` is the only gate;
  messages from any other chat are ignored without a reply. Anyone who learns the bot
  token can take over the bot account entirely, which no setting here can prevent.
- **Message content goes to OpenAI** when transcription or enrichment is enabled.
  Setting `LLM_MODEL=off` disables enrichment; leaving `OPENAI_API_KEY` unset
  disables both, and voice notes are then stored without a transcript.
- **Secrets are redacted from replies**, not from your terminal. The bot strips known
  tokens from any error text before sending it to Telegram, because provider errors
  sometimes quote the request. Logs are not sanitised the same way.
- **Notes are committed and pushed** to whatever remote the vault clone points at. If
  that repository is public, so are your notes. Use a private one.
