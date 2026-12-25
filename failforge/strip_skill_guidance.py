#!/usr/bin/env python3
"""Remove <skill_guidance> blocks from JSONL file."""

import re
import sys

INPUT = sys.argv[1] if len(sys.argv) > 1 else "./data/recovered_with_skill.jsonl"
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else INPUT.replace(".jsonl", "_no_skill.jsonl")

pattern = re.compile(r"\\n\\n<skill_guidance>\\n.*?\\n</skill_guidance>\\n", re.DOTALL)

count = 0
modified = 0
with open(INPUT) as fin, open(OUTPUT, "w") as fout:
    for line in fin:
        count += 1
        new_line = pattern.sub("", line)
        if new_line != line:
            modified += 1
        fout.write(new_line)

print(f"Total lines: {count}")
print(f"Modified (skill removed): {modified}")
print(f"Output: {OUTPUT}")
