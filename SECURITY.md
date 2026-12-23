# Security Policy

Full vulnerability-disclosure policy lives on the website:

- **Policy:** <https://engrava.ai/security/>
- **Machine-readable (RFC 9116):** <https://engrava.ai/.well-known/security.txt>

This file is the GitHub-side pointer so that the "Report a vulnerability"
surface in the Security tab resolves. The website is the source of truth
and is updated when the policy changes; if the two ever diverge, trust
the website.

## In scope

- The runners, adapters, integrations and scripts in this repository.
- The published result rows, reproduction artifacts and `leaderboard.json`
  in this repository.

## Out of scope

- The `engrava` package itself: report it as described in
  [sovantica/engrava](https://github.com/sovantica/engrava/security).
- Third-party services and upstream harnesses the runners call (model
  APIs, dataset hosts, upstream benchmark code): report upstream to the
  vendor.

## Reporting

Preferred channel: email **security@engrava.ai** with:

- A short description of the issue and its impact.
- Reproduction steps, the affected commit SHA, and a synthetic
  proof-of-concept if you have one.
- Your preferred contact and whether you want public credit in the
  advisory.

Do not post reproduction steps or proof-of-concept payloads in a public
issue or pull request while the finding is open.

## Out-of-band channel

If email is compromised or unreachable, open a private
[GitHub Security Advisory][advisories]. Do not open a public issue for
a live vulnerability.

[advisories]: https://github.com/sovantica/engrava-benchmark/security/advisories

## What to expect

- Initial acknowledgment within three business days.
- A status update within ten business days with a triage severity and
  a rough fix timeline.
- Credit in the release note. Anonymous reports are equally welcome.

See <https://engrava.ai/security/> for the full policy surface.
