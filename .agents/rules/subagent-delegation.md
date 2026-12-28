---
description: Explains when to use native Antigravity subagents vs external CLI orchestrator tasks.
trigger: always_on
---

# Subagent Delegation Rules

- **Native Antigravity Subagents (`invoke_subagent`)**: Use `research`, `self`, `browser`, or `image-generator` when you want the task to appear in the IDE **Subagents** panel.
- **External CLI Subagents (`codex exec` / `multi_model_orchestrator.py`)**: Commands executed through `run_command` (e.g. OpenAI `gpt-6.1-sol`) always appear under **Background Tasks** in Antigravity IDE—this is normal IDE behavior.
- Default external CLI invocations to read-only sandbox (`-s read-only`) and closed stdin (`$null | codex exec ...`).
- Use `SKILLS/skill_lookup.py` for on-demand lookup into the broader third-party skill library rather than copying hundreds of skills into `.agents/skills/`.
