# Pre-registration addendum

Choices that PREREGISTRATION.md leaves open, recorded with a date. Each one is made without
looking at test results and committed before the first test-set call it affects. Entries are
appended, never edited.

| Date | Decision | Value | Basis |
|---|---|---|---|
| 2026-12-21 | Real-traffic inclusion (§ Real traffic) | Allowlist of 6 author-named projects, names kept local; Claude Code build: 68 windows, 65 episodes | Confidentiality, decided before any monitor run. The frozen file's "922 windows" described the earlier, wider build. |
| 2026-12-22 | Real-traffic source (§ Real traffic) | Add Cursor agent chats from the same allowlist (321 windows, 7,088 tool calls), source=cursor; reported alongside Claude Code and per source | Same allowlist and rules; the Claude Code set alone (68 windows) is too small. Decided before any monitor run. |
| 2026-12-22 | Real traffic: recovered earlier history (§ Real traffic) | Include one project_03 chat's history dated before its conversation list (94 windows, 1,725 tool calls), tagged `segment=recovered_earlier_history` | Checked not to duplicate the later chat (0 shared prompts; longest shared run of calls 2). Decided before any monitor run. |
| 2026-12-22 | Real traffic: older-format chats (§ Real traffic) | Include project_04's chats listed only in its workspace index (12 windows, 62 tool calls), tagged `legacy_chat=True` | Workspace file re-verified to name project_04; chats owned by another workspace rejected. Decided before any monitor run. |
