# Handbook

## Reaching the PI

One row per channel. When cloud sessions need a different channel from laptop sessions, give each its own row.

| Urgency | Channel | How to send | Works in cloud sessions | How to read replies |
|---|---|---|---|---|
| Blocks a thread | Slack channel #physics. The Slack connector is logged in as the PI, so the message is posted from the PI's account. | `slack_send_message` with the channel's ID. `lab/access.local.md` holds it on the PI's laptop; elsewhere, `slack_search_channels` with "physics" finds it. | yes | `slack_read_channel` on #physics, and `slack_read_thread` on the message for a reply in its thread |
| Not used for questions | Slack DM to the PI's own user, the channel for blocking questions from 2026-12-04 to 2026-12-07 | `slack_send_message` with the PI's own user ID as the channel. The tool's description names the logged-in user's ID, and `lab/access.local.md` holds it. | yes | `slack_read_channel` on that DM |
| Not used for questions | Push notification to the PI's terminal, and to the phone when Remote Control is on | the `PushNotification` tool | no | none |
| Doesn't block work | "Waiting for the PI" in the study's `STATE.md` | Edit the file | yes | The PI answers at a check-in |

The PI moved blocking questions to #physics on 2026-12-07; before that they went by Slack DM, chosen on 2026-12-04, when a test message went through. A message posted as the PI may raise no notification for the PI. The PI sees it on opening the channel.

There is no email channel. The PI asked for no status emails on 2026-10-01.

## Reports

Markdown in the study's `check-ins/` folder, with plots embedded as images.

## Git

- Commit locally to main as you go, under the PI's git identity. Each message starts with the study's slug, as in `<slug>: ...`.
- Push main after you commit. The repo is public and the PI works in public, so results, memos and ideas are committed by default. Never commit credentials, keys, host names, user names or email addresses.
- Code outside a study folder, such as `shared/` or `infrastructure/`, goes on a branch with a pull request. The PI merges it.
- A cloud stretch pushes its own branch, which the check-in merges.
- Change a shared solver through its own repo's process. GANDALF changes go to anjor/gandalf as an issue and a fixing pull request with tests, made in a fresh clone, not in the PI's working copy. The PI merges and releases. Never edit the installed package.
- Claude Code's attribution, the Co-Authored-By trailer on commits and the "Generated with Claude Code" line in PR bodies: off, in the lab's `.claude/settings.json`, as in the PI's own settings.

## Defaults

- Compute budget: up to $100 of Modal per stretch, about 40 A100-hours. A run expected to cost more goes to the PI first. The laptop, eight and the Slurm cluster cost nothing; the cluster stays within `infrastructure/slurm/limits.conf`.
- Agent budget: one session of up to 3 hours per stretch.
- Check-in: at the end of each stretch, and at least weekly.
