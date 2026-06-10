#!/usr/bin/env python3
"""Validate the space-spatial-constraints skill folder."""

from __future__ import annotations

import re
import sys
from pathlib import Path


NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def parse_frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---\n"):
        fail("SKILL.md must start with YAML frontmatter")
    end = text.find("\n---\n", 4)
    if end == -1:
        fail("SKILL.md frontmatter must end with ---")

    fields: dict[str, str] = {}
    for raw_line in text[4:end].splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            fail(f"Invalid frontmatter line: {raw_line}")
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip('"').strip("'")
    return fields


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    skill_md = root / "SKILL.md"
    openai_yaml = root / "agents" / "openai.yaml"

    for required in [
        skill_md,
        openai_yaml,
        root / "scripts" / "extract_spatial_constraints.py",
        root / "scripts" / "spatial_measurement_core.py",
        root / "references" / "schema.md",
        root / "references" / "workflow.md",
    ]:
        if not required.exists():
            fail(f"Missing required file: {required.relative_to(root)}")

    text = skill_md.read_text(encoding="utf-8")
    fields = parse_frontmatter(text)
    name = fields.get("name", "")
    description = fields.get("description", "")

    if name != root.name:
        fail(f"Skill name '{name}' must match folder name '{root.name}'")
    if not NAME_RE.match(name):
        fail(f"Invalid skill name: {name}")
    if len(description) < 120:
        fail("description should clearly describe what the skill does and when to use it")
    if "TODO" in text:
        fail("SKILL.md still contains TODO")

    yaml_text = openai_yaml.read_text(encoding="utf-8")
    if f"${name}" not in yaml_text:
        fail("agents/openai.yaml default_prompt must mention the skill as $space-spatial-constraints")

    print(f"OK: {name}")


if __name__ == "__main__":
    main()
