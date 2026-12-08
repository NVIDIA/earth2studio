# Earth2Studio Contribution Guide

Thanks for your interest in contributing to Earth2Studio.
Your contribution will be a valued addition to the code base; we
ask that you read this page and understand our contribution process.

Refer to the [developer guide](https://nvidia.github.io/earth2studio/main/userguide/developer/)
for more details.

## Pull Requests

The brief developer workflow for code contributions is as follows:

1. Developers must first [fork](https://help.github.com/en/articles/fork-a-repo)
the Earth2Studio repository.

2. Push code, tests and updated documentation to a branch on the fork. Ensure pre-commit
checks have passed.

3. Once the code changes are staged on the fork and ready for review, a
[Pull Request](https://help.github.com/en/articles/about-pull-requests) using the
template.

4. Ensure code passes the CI pipeline by asking a maintainer to trigger CI.

5. Address reviewer feedback and merge.

Changelog updates are handled by an agent on a nightly basis; individual PRs do
not need to edit `CHANGELOG.md`. Use a descriptive PR title and summary so the
agent can capture the changes accurately.

## Issues

We use [GitHub issues](https://github.com/NVIDIA/earth2studio/issues) to track bugs,
feature requests and questions.
You can use the provided templates and ensure your description is clear and has
sufficient information to reproduce the issue.

## License

The details of the license of Earth2Studio are detailed in the [LICENSE](./LICENSE)
file. By contributing you agree that your contributions will be licensed the same.
