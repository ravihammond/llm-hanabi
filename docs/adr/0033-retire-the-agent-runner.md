---
status: accepted
supersedes:
  - "0012"
  - "0014"
---

# Retire the Agent Runner

The project no longer uses the repository-managed agent runner. Its Docker
bridge and automated Git publisher served that runner alone, so we removed
them along with its configuration and dependencies. The application and its
browser tests keep their existing Docker and Playwright workflows.
