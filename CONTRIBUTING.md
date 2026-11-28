# Contributing to Skeg

## Start with an issue

Search [existing issues](https://github.com/skegdb/skeg/issues) first. Open or
use an issue before starting a pull request for a bug or a proposed change.
Keep it to one problem or request. For changes to an API, a storage format or
a default, discuss the approach in the issue before implementing it. A typo or
broken documentation link can go directly to a pull request.

- For a bug, include the Skeg version, operating system and architecture, and
  the shortest steps that reproduce it. Say what you expected and what happened.
- For a proposal, describe the user problem and how we can tell it is solved.
- Use synthetic data when possible. Remove credentials and private data from
  examples, logs and attachments.
- [Report vulnerabilities privately](SECURITY.md).

## Keep changes focused

Link the issue and keep the pull request to one logical change. Leave unrelated
refactoring and formatting for separate work. In a few sentences, explain what
changed, why, and how you checked it. Update the user documentation when
behaviour changes.

For a bug fix, start with a regression test that fails for the reason you are
fixing. Describe the checks you actually ran and mention any relevant gaps.
Keep code comments focused on behaviour and constraints that are hard to infer
from the code.

## Using AI and writing tools

AI assistance is welcome. A short note about how you used it is appreciated
and optional. Keep issues small enough to discuss and changes small enough to
review. Before posting, read the full diff and check the code, tests and
claims you are asking others to review. Be ready to explain your decisions
and revise the work.

We prefer brief, clear descriptions in your own words. Translation and
editing tools are welcome. Post issues, review comments and replies yourself
after reading and checking them. Every contribution needs a person who can
answer questions and take responsibility for what was submitted.

## Follow through

Reply to requests for information or review. If you need time, leave a brief
update or mark the pull request as a draft. If you stop working on it, say
where you left off and close the pull request so someone else can pick up the
issue. A reproducible bug can stay open for another contributor.

Maintainers may close a pull request or an incomplete report when a request
for information goes unanswered. The discussion can resume when someone has
the missing details or is ready to continue the work.

## Commits

Make one logical change per commit. Use a single-line subject of at most
72 characters, starting with a capital letter and ending without a period.
Add a body when the reason needs explanation. Use the same style for the
pull request title.

Please try to sign your commits with `git commit -S`. Signing is optional
today and may become a merge requirement later. [GitHub's guide to signing commits](https://docs.github.com/en/authentication/managing-commit-signature-verification/signing-commits)
covers setup.

## Working with others

Follow the [skegdb code of conduct](https://github.com/skegdb/.github/blob/main/CODE_OF_CONDUCT.md).
Treat people with respect, including newcomers. Keep disagreement focused on
the proposal, its trade-offs and the evidence. Give people time to respond and
continue existing discussions when they already cover your question. Respect
the privacy of others in examples, screenshots and logs.

Submit only work you have the right to contribute under Skeg's
[Apache-2.0 license](LICENSE).
