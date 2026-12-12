# Security Policy

This policy explains which versions receive security fixes and how to report a vulnerability in this research codebase.

## Supported versions

Security fixes apply to the following versions:

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |
| < 1.0   | No        |

<!-- TODO(verify): the repository has no release tags or version file, so the 1.0.x support window could not be checked. Confirm the supported versions or replace this table with "latest main". -->

## Reporting a vulnerability

Do not disclose a vulnerability publicly, for example by opening a public GitHub issue. Report it privately instead:

1. **Email the maintainers.** Send the report to [security@pxalabs.org](mailto:security@pxalabs.org), or contact the organization administrators.
2. **Include details.** Describe the vulnerability, include steps or code to reproduce it, and explain the potential impact.
3. **Expect an acknowledgement.** We will acknowledge receipt of your report within 48 hours and work to provide a resolution or patch as quickly as possible.

## Credentials and data

The repository must not contain secrets. Hugging Face and Kaggle publication uses a Kaggle Secret at run time, and no token is stored in the repository. If you find a committed credential, report it through the channel above.
