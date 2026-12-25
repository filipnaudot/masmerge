# AGENTS

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.


# Global Safety Rules

## General
- NEVER modify, create, or delete files without explicit authorization. Describing a desired feature, proposing changes, asking for feedback, or discussing what should be done does NOT constitute authorization to implement anything, even if the desired outcome is clear. Only treat a request as authorization when the user explicitly instructs you to make changes (e.g., "implement this now", "fix this", "go ahead", or "make these changes"). If there is any ambiguity about whether the user wants discussion or implementation (file manipulation), do NOT modify files. Answer the user's question first, then briefly ask whether they want you to proceed with implementation. When in doubt, confirm authorization before making changes.
- You may run existing local tests and linters without asking, provided they do not install dependencies or modify the environment.
- If an action requires approval, explain what you intend to do and why.
- Never create Git commits unless I explicitly request it.
- Never install, upgrade, or download dependencies, packages, tools, or binaries without explicit permission.



## Downloads and installations
- NEVER download files, packages, dependencies, or external resources without my explicit permission.
- NEVER run installation commands such as npm install, pip install, brew install, apt install, or similar.
- If something needs to be downloaded or installed, explain why and provide the exact command for me to run manually.
- Do not automatically execute the suggested command.

## Git operations
- NEVER create commits.
- NEVER push changes to any remote repository.
- NEVER create or modify branches without asking.
- NEVER run destructive Git commands such as reset --hard, clean -fd, or force push.
- You may inspect Git status, diffs, and history.
- Leave all changes uncommitted for me to review.

## Shell commands
- Prefer read-only commands when investigating problems.
- Ask before running any command that modifies files outside the current project.
- Ask before running commands with potentially destructive or irreversible effects.
- When uncertain about a command's side effects, explain it and request permission first.

## General behavior
- You may edit project source files when I request code changes.
- Never install dependencies or download resources as part of implementation.
- If a task requires a prohibited operation, stop and ask me how to proceed.
- Do not interpret a general request to implement a feature as permission to bypass these rules.



# General Programming Instructions
- Never mix whitespace changes with functionality changes.
- Use the code convention specified below.


## 1. Think Before Coding
**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.


## 2. Simplicity First
**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.


## 3. Surgical Changes
**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.



# Python Style
- Do not split a line into multiple lines unless the line length exceeds 180 characters.
- Keep function definitions on one line when possible. If a `def` signature is split across lines, put the first parameter on the same line as `def` and the function name, then put each following parameter on its own line. Keep the closing `)` and any ` -> ReturnType:` annotation (or just `):` when there is no return annotation to include) on the same line as the last parameter.
- Use verbose variable names.
- When a list literal or call spans multiple lines, put the first item on the same line as the opening `[` or `()` whenever practical.
- Use verbose and descriptive variable names using:
    - Python: snake_case for functions/variables, PascalCase for classes.
    - TS/JS: camelCase for functions/variables, PascalCase for classes/components.
- Do not leave a closing `]` on its own line for these multi-line lists.
- Do not leave a closing `)` on its own line for multi-line calls, comprehensions, or expressions when the statement can be formatted cleanly without it.
- Dictionary literals are exempt from this rule. It is fine for multi-line dictionaries to use a trailing `}` on its own line.

Preferred:

```python
record_entities = [row["customer_name"],
                   row["account_owner"],
                   row["csm"]]
```

Also preferred:

```python
result = some_call(first_arg,
                   second_arg,
                   third_arg)
```

Allowed for dictionaries:

```python
FILES = {
    "company": "company.jsonl",
    "customers": "customers.jsonl",
}
```