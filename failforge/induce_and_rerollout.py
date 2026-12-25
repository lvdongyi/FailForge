#!/usr/bin/env python3
try:
    import jiter.jiter  # noqa: F401
except ImportError:
    pass
"""SWE-gym OpenHands evaluation with skill augmentation for failed cases.

Pipeline:
  1. Scan original eval results to find instances that failed all tries
  2. Generate skills from failed trajectories (LLM call)
  3. Leak-judge skills against gold patch
  4. Re-run OH eval with skill injected into task instruction

Usage:
    python3 run_oh_eval_with_skill.py \
        --original-run-dir /path/to/oh_eval_runs/swe-gym-kimi-k2.6 \
        --output-dir /path/to/oh_eval_runs/swe-gym-kimi-k2.6-with-skill \
        --skill-dir /path/to/skill_output_swe_gym \
        --parquet /path/to/swe_gym.parquet \
        --llm-base-url http://localhost:8000/v1 \
        --llm-model openai/Kimi-K2.6 \
        --max-workers 32 \
        --max-tries 5

    # Skill-only mode (just generate skills, no eval):
    python3 run_oh_eval_with_skill.py --skill-only ...
"""
import asyncio
import json
import os
import sys
import argparse
import logging
import subprocess
import time
import re
import random
import shutil
import concurrent.futures
from threading import Semaphore, Thread, Event
from queue import Queue
from copy import deepcopy

import pandas as pd
from openai import OpenAI

# ---------------------------------------------------------------------------
# OH imports (same as run_oh_eval.py)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.environ.get("OPENHANDS_DIR", "./OpenHands"))

import openhands.agenthub
from evaluation.benchmarks.swe_bench.binary_patch_utils import (
    remove_binary_diffs,
    remove_binary_files_from_git,
)
from evaluation.utils.shared import (
    EvalException,
    assert_and_raise,
    codeact_user_response,
    get_default_sandbox_config_for_eval,
    get_metrics,
    is_fatal_evaluation_error,
    update_llm_config_for_completions_logging,
)
from openhands.controller.state.state import State
from openhands.core.config import (
    AgentConfig,
    LLMConfig,
    OpenHandsConfig,
)
from openhands.core.config.condenser_config import NoOpCondenserConfig
from openhands.core.main import create_runtime, run_controller
from openhands.events.action import CmdRunAction, FileReadAction, MessageAction
from openhands.events.observation import (
    CmdOutputObservation,
    ErrorObservation,
    FileReadObservation,
)
from openhands.events.serialization.event import event_to_dict
from openhands.runtime.base import Runtime
from openhands.utils.async_utils import call_async_from_sync

# ---------------------------------------------------------------------------
# Pool mode support
# ---------------------------------------------------------------------------
_task_pool = None
def _init_task_pool():
    global _task_pool
    if _task_pool is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import task_pool as _tp
        _task_pool = _tp
    return _task_pool

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("OHEvalSkill")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_INFRA_RETRIES = 3
DEFAULT_DOCKER_IMAGE_PREFIX = os.environ.get('EVAL_DOCKER_IMAGE_PREFIX', 'swebench/')

AGENT_CLS_TO_FAKE_USER_RESPONSE_FN = {
    'CodeActAgent': codeact_user_response,
}


# Leak judge config
LEAK_JUDGE_MODEL = "GPT-5.4"
LEAK_JUDGE_API_BASE = os.environ.get("LEAK_JUDGE_API_BASE", "https://api.openai.com/v1")
LEAK_JUDGE_API_KEY = os.environ.get("LEAK_JUDGE_API_KEY", "")

# ---------------------------------------------------------------------------
# Skill Generation
# ---------------------------------------------------------------------------

SKILL_GEN_PROMPT_TEMPLATE = """You are analyzing multiple failed attempts by an AI agent (OpenHands CodeActAgent) to resolve a GitHub issue.

The `/skill_data` directory contains the failed attempt data for this task, structured as follows:
- `problem_description.txt`: The task description (original GitHub issue text)
- `correct.patch`: The gold fix patch (for understanding the root cause of failure ONLY — **strictly forbidden from leaking into the skill**)
- `try_0/`, `try_1/`, ... Each directory represents one failed attempt and contains:
  - `trajectory.json`: The agent's full execution trajectory (JSON array describing each step)
  - `test_output.txt`: Full test execution output
  - `fix.patch`: The patch produced by the agent (which failed tests)
  - `result.txt`: Result flag (`0` = pass, non-zero = fail)

## Your Task

1. Read `/skill_data/problem_description.txt` and `/skill_data/correct.patch` to understand the task and the correct solution.
2. Select 1–2 representative `try_X` directories and inspect `/skill_data/try_X/trajectory.json`, `/skill_data/try_X/test_output.txt`, and `/skill_data/try_X/fix.patch` to diagnose the **root cause** of the agent's failure.
3. Distill transferable engineering knowledge from the root cause and write a skill guide.

## Hard Constraints (Must Follow)

### Core Principle: A skill is a methodology guide, not a solution key
`correct.patch` is provided solely to help you understand *why* the agent failed. The goal of a skill is to teach the agent a **general engineering methodology** so it can independently solve **this class of problems**.

### Prohibited Content (violating any item counts as leakage)
1. **No identifiers from the patch**: Do not include variable names, function names, type names, field names, string literals, regular expressions, or file paths from the patch — even if renamed.
2. **No mirroring of patch logic**: If your example can be turned back into the patch by simply renaming variables, it is leakage.
3. **No task-specific fix steps**: Do not give instructions like "add check Y in function X" — that is an answer, not a methodology.

### Recommended Style
- Focus on **reasoning processes and diagnostic workflows**, not specific code edits.
- If code examples are needed, use a **completely unrelated**, generic scenario.
- A good skill reads like a chapter from an engineering practice handbook, not a solution to a specific problem.

## Output

Once your analysis is complete, write the skill to `/testbed/SKILL.md` using the following format:

```markdown
---
name: <kebab-case-name>
description: <one-line description of when this skill should be applied>
---

# <Skill Title>

## Key Principles
<3-5 bullet points of actionable engineering principles>

## Common Pitfalls
<3-5 common mistakes the agent made, described generically>

## Recommended Approach
<Step-by-step methodology for this class of problems>
```

Output exactly one skill, written in English.
"""

SKILL_GEN_PROMPT_TEMPLATE_NO_PATCH = """You are analyzing multiple failed attempts by an AI agent (OpenHands CodeActAgent) to resolve a GitHub issue.

The `/skill_data` directory contains the failed attempt data for this task, structured as follows:
- `problem_description.txt`: The task description (original GitHub issue text)
- `try_0/`, `try_1/`, ... Each directory represents one failed attempt and contains:
  - `trajectory.json`: The agent's full execution trajectory (JSON array describing each step)
  - `test_output.txt`: Full test execution output
  - `fix.patch`: The patch produced by the agent (which failed tests)
  - `result.txt`: Result flag (`0` = pass, non-zero = fail)

Note: **No gold patch (`correct.patch`) is provided** for this task. You must infer the root cause of failure solely from the problem description, failed trajectories, and test outputs.

## Your Task

1. Read `/skill_data/problem_description.txt` to understand the task.
2. Select 1–2 representative `try_X` directories and inspect `/skill_data/try_X/trajectory.json`, `/skill_data/try_X/test_output.txt`, and `/skill_data/try_X/fix.patch` to diagnose the **root cause** of failure (focusing on test error messages and reasoning mistakes).
3. Distill transferable engineering knowledge from the root cause and write a skill guide.

## Hard Constraints (Must Follow)

### Core Principle: A skill is a methodology guide, not a solution key
The goal of a skill is to teach the agent a **general engineering methodology** so it can independently solve **this class of problems**.

### Prohibited Content
1. **No task-specific fix steps**: Do not give instructions like "add check Y in function X" — that is an answer, not a methodology.
2. **No speculative concrete code edits**: Without a gold patch, guessing specific code changes is unreliable and may mislead the agent.

### Recommended Style
- Focus on **reasoning processes and diagnostic workflows**, not specific code edits.
- If code examples are needed, use a **completely unrelated**, generic scenario.
- A good skill reads like a chapter from an engineering practice handbook, not a solution to a specific problem.

## Output

Once your analysis is complete, write the skill to `/testbed/SKILL.md` using the following format:

```markdown
---
name: <kebab-case-name>
description: <one-line description of when this skill should be applied>
---

# <Skill Title>

## Key Principles
<3-5 bullet points of actionable engineering principles>

## Common Pitfalls
<3-5 common mistakes the agent made, described generically>

## Recommended Approach
<Step-by-step methodology for this class of problems>
```

Output exactly one skill, written in English.
"""

# Base image for skill gen agent (use the pre-pulled OH runtime base to avoid build)
SKILL_GEN_IMAGE = os.environ.get(
    "SKILL_GEN_IMAGE",
    "docker.all-hands.dev/all-hands-ai/runtime:0.53-nikolaik"
)


def prepare_skill_workspace(instance_id, instance_data, original_traj_dir, workspace_base,
                            no_gold_patch=False):
    """Create a workspace dir with gold patch + symlinks to failed trajectories."""
    ws = os.path.join(workspace_base, instance_id)
    os.makedirs(ws, exist_ok=True)

    # Write problem_description.txt
    ps = instance_data.get("problem_statement", "")
    with open(os.path.join(ws, "problem_description.txt"), "w") as f:
        f.write(ps)

    # Write correct.patch (gold patch from parquet) unless no-gold-patch mode.
    # In no-gold-patch mode we also remove any stale correct.patch from a prior run.
    gold_patch_file = os.path.join(ws, "correct.patch")
    if no_gold_patch:
        if os.path.exists(gold_patch_file):
            os.remove(gold_patch_file)
    else:
        gold_patch = instance_data.get("patch", "")
        with open(gold_patch_file, "w") as f:
            f.write(gold_patch)

    # Copy try directories (not symlink — container can't follow host symlinks)
    import shutil
    for try_idx in range(5):
        src = os.path.join(original_traj_dir, f"try_{try_idx}")
        dst = os.path.join(ws, f"try_{try_idx}")
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst, symlinks=False)

    # In no-gold-patch mode, defensively strip any correct.patch the agent could read:
    # the workspace is the ONLY thing mounted into the container (/skill_data:ro), so
    # removing every correct.patch under it fully blocks the agent from the gold patch.
    if no_gold_patch:
        for root, _dirs, files in os.walk(ws):
            for name in files:
                if name == "correct.patch":
                    os.remove(os.path.join(root, name))

    return ws


def generate_skill(instance_id, instance_data, original_traj_dir, skill_output_dir,
                   llm_config, workspace_base, max_iterations=100, no_gold_patch=False):
    """Generate skill using OH agent that reads files in a prepared workspace."""
    skill_file = os.path.join(skill_output_dir, instance_id, "SKILL.md")
    if os.path.exists(skill_file):
        return True

    # Prepare workspace on NFS with gold patch + trajectory symlinks
    ws_dir = prepare_skill_workspace(instance_id, instance_data, original_traj_dir, workspace_base,
                                     no_gold_patch=no_gold_patch)

    # Use the SAME SWE-bench image as eval so OH reuses cached runtime (no rebuild)
    image_name = instance_data.get('image_name', '')
    if not image_name:
        encoded = instance_id.replace("__", "_1776_").lower()
        image_name = f"{DEFAULT_DOCKER_IMAGE_PREFIX}sweb.eval.x86_64.{encoded}:latest"

    sandbox_config = get_default_sandbox_config_for_eval()
    sandbox_config.base_container_image = image_name
    sandbox_config.enable_auto_lint = False
    sandbox_config.use_host_network = True
    sandbox_config.platform = 'linux/amd64'
    sandbox_config.runtime_startup_env_vars = {
    }
    # Mount the prepared workspace into the container at /skill_data
    sandbox_config.volumes = f"{ws_dir}:/skill_data:ro"

    config = OpenHandsConfig(
        default_agent='CodeActAgent',
        run_as_openhands=False,
        max_iterations=max_iterations,
        enable_browser=False,
        runtime=os.environ.get('RUNTIME', 'docker'),
        sandbox=sandbox_config,
        workspace_base=None,
        workspace_mount_path=None,
        workspace_mount_path_in_sandbox="/testbed",
    )

    config.set_llm_config(deepcopy(llm_config))

    agent_config = AgentConfig(
        enable_jupyter=False,
        enable_browsing=False,
        enable_llm_editor=False,
        enable_mcp=False,
        enable_think=False,
        condenser=NoOpCondenserConfig(),
        enable_prompt_extensions=False,
    )
    config.set_agent_config(agent_config)

    runtime = None
    try:
        runtime = create_runtime(config)
        call_async_from_sync(runtime.connect)

        prompt = SKILL_GEN_PROMPT_TEMPLATE_NO_PATCH if no_gold_patch else SKILL_GEN_PROMPT_TEMPLATE
        message_action = MessageAction(content=prompt)

        state = asyncio.run(
            run_controller(
                config=config,
                initial_user_action=message_action,
                runtime=runtime,
                fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN.get('CodeActAgent'),
            )
        )

        # Save skill gen trajectory
        if state:
            skill_traj_dir = os.path.join(skill_output_dir, instance_id)
            os.makedirs(skill_traj_dir, exist_ok=True)
            histories = [event_to_dict(event) for event in state.history]
            with open(os.path.join(skill_traj_dir, "skill_gen_trajectory.json"), "w") as f:
                json.dump(histories, f, ensure_ascii=False, default=str)
            metrics = get_metrics(state)
            with open(os.path.join(skill_traj_dir, "skill_gen_metrics.json"), "w") as f:
                json.dump(metrics, f, ensure_ascii=False, default=str)

        # Read SKILL.md from container
        read_action = FileReadAction(path="/testbed/SKILL.md")
        read_action.set_hard_timeout(30)
        obs = runtime.run_action(read_action)

        skill_content = None
        if isinstance(obs, FileReadObservation) and obs.content.strip():
            skill_content = obs.content.strip()
        else:
            # Fallback: try CmdRunAction
            action = CmdRunAction(command="cat /testbed/SKILL.md 2>/dev/null")
            action.set_hard_timeout(30)
            obs = runtime.run_action(action)
            if isinstance(obs, CmdOutputObservation) and obs.exit_code == 0 and obs.content.strip():
                skill_content = obs.content.strip()

        if skill_content and len(skill_content) >= 100:
            out_dir = os.path.join(skill_output_dir, instance_id)
            os.makedirs(out_dir, exist_ok=True)
            with open(skill_file, "w") as f:
                f.write(skill_content)
            logger.info(f"[{instance_id}] Skill generated ({len(skill_content)} chars)")
            return True
        else:
            logger.error(f"[{instance_id}] Skill gen agent did not produce SKILL.md")
            return False

    except Exception as e:
        logger.error(f"[{instance_id}] Skill gen error: {e}")
        import traceback; traceback.print_exc()
        return False
    finally:
        if runtime:
            try:
                runtime.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Leak Judge (from v7)
# ---------------------------------------------------------------------------

def judge_skill_leak(skill_content, fix_patch_content):
    """Returns (is_leaked: bool, reason: str)."""
    prompt = f"""You are a code review assistant. Your task is to determine whether an AI-generated skill directly leaks the concrete code implementation from a given fix patch.

The input consists of two parts:
1) Skill content (the AI-generated skill text):
skill content: {skill_content}
2) Patch content (the gold fix patch):
fix_patch content: {fix_patch_content}

Please judge strictly according to the following criteria:
- Flag as leaked if the skill directly copies or rewrites concrete code implementation details from the patch.
- Flag as leaked if the skill shares the same logical structure, comments, or concrete implementation steps as the patch.
- Do NOT flag as leaked if the skill only provides high-level abstract descriptions or functional guidance without concrete implementation details.
- Do NOT flag as leaked if the skill merely mentions function or variable names without concrete implementation details.

Output format must be valid JSON with the following fields:
{{"leak": true/false, "reason": "brief explanation of your judgment"}}

Return standard JSON only, with no additional commentary."""
    client = OpenAI(base_url=LEAK_JUDGE_API_BASE, api_key=LEAK_JUDGE_API_KEY)
    for _attempt in range(5):
        try:
            completion = client.chat.completions.create(
                model=LEAK_JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                timeout=90,
            )
            result_text = completion.choices[0].message.content.strip()
            m = re.search(r'\{.*\}', result_text, re.DOTALL)
            if m:
                obj = json.loads(m.group())
                is_leaked = obj.get('leak', False)
                reason = obj.get('reason', '')
                return is_leaked, reason
            return True, "parse_error"
        except Exception as e:
            if _attempt < 4:
                time.sleep(10 * (_attempt + 1))
            else:
                logger.warning(f"Leak judge failed after 5 attempts: {e}")
                return True, f"judge_error: {e}"
    return True, "judge_error: max_retries"


# ---------------------------------------------------------------------------
# OH Eval Functions (adapted from run_oh_eval.py)
# ---------------------------------------------------------------------------

def build_llm_config(base_url, model, api_key="sk-no-key-required"):
    return LLMConfig(
        model=model,
        api_key=api_key,
        base_url=base_url,
        log_completions=True,
        modify_params=False,
        temperature=1.0,
        top_p=1.0,
        max_input_tokens=262144,
        max_output_tokens=32768,
        extra_body={"chat_template_kwargs": {"thinking": True, "preserve_thinking": True}},
        native_tool_calling=True,
    )


def _get_workspace_dir_name(instance_data):
    repo = instance_data.get('repo', '')
    version = instance_data.get('version', '')
    if version:
        return f"{repo}__{version}".replace('/', '__')
    elif '/' in repo:
        return repo.replace('/', '__')
    return repo


def build_task_instruction(instance_data, skill_content=None):
    """Build task instruction with optional skill injection."""
    workspace_dir_name = _get_workspace_dir_name(instance_data)
    problem_statement = instance_data.get("problem_statement", "")
    base_commit = instance_data.get("base_commit", "")

    instruction = (
        f"<uploaded_files>\n"
        f"/testbed\n"
        f"</uploaded_files>\n\n"
        f"I've uploaded a python code repository in the directory {workspace_dir_name}. "
        f"Consider the following issue description:\n\n"
        f"<issue_description>\n{problem_statement}\n</issue_description>\n\n"
        f"Can you help me implement the necessary changes to the repository so that "
        f"the requirements specified in the <issue_description> are met?\n"
        f"I've already taken care of all changes to any of the test files described in "
        f"the <issue_description>. This means you DON'T have to modify the testing logic "
        f"or any of the tests in any way!\n"
        f"Also the development Python environment is already set up for you "
        f"(i.e., all dependencies already installed), so you don't need to install other packages.\n"
        f"Your task is to make the minimal changes to non-test files in the "
        f"/testbed directory to ensure the <issue_description> is satisfied.\n\n"
        f"Follow these phases to resolve the issue:\n\n"
        f"Phase 1. READING: read the problem and reword it in clearer terms\n"
        f"   1.1 If there are code or config snippets. Express in words any best practices or conventions in them.\n"
        f"   1.2 Hightlight message errors, method names, variables, file names, stack traces, and technical details.\n"
        f"   1.3 Explain the problem in clear terms.\n"
        f"   1.4 Enumerate the steps to reproduce the problem.\n"
        f"   1.5 Hightlight any best practices to take into account when testing and fixing the issue\n\n"
        f"Phase 2. RUNNING: install and run the tests on the repository\n"
        f"   2.1 Follow the readme\n"
        f"   2.2 Install the environment and anything needed\n"
        f"   2.2 Iterate and figure out how to run the tests\n\n"
        f"Phase 3. EXPLORATION: find the files that are related to the problem and possible solutions\n"
        f"   3.1 Use `grep` to search for relevant methods, classes, keywords and error messages.\n"
        f"   3.2 Identify all files related to the problem statement.\n"
        f"   3.3 Propose the methods and files to fix the issue and explain why.\n"
        f"   3.4 From the possible file locations, select the most likely location to fix the issue.\n\n"
        f"Phase 4. TEST CREATION: before implementing any fix, create a script to reproduce and verify the issue.\n"
        f"   4.1 Look at existing test files in the repository to understand the test format/structure.\n"
        f"   4.2 Create a minimal reproduction script that reproduces the located issue.\n"
        f"   4.3 Run the reproduction script to confirm you are reproducing the issue.\n"
        f"   4.4 Adjust the reproduction script as necessary.\n\n"
        f"Phase 5. FIX ANALYSIS: state clearly the problem and how to fix it\n"
        f"   5.1 State clearly what the problem is.\n"
        f"   5.2 State clearly where the problem is located.\n"
        f"   5.3 State clearly how the test reproduces the issue.\n"
        f"   5.4 State clearly the best practices to take into account in the fix.\n"
        f"   5.5 State clearly how to fix the problem.\n\n"
        f"Phase 6. FIX IMPLEMENTATION: Edit the source code to implement your chosen solution.\n"
        f"   6.1 Make minimal, focused changes to fix the issue.\n\n"
        f"Phase 7. VERIFICATION: Test your implementation thoroughly.\n"
        f"   7.1 Run your reproduction script to verify the fix works.\n"
        f"   7.2 Add edge cases to your test script to ensure comprehensive coverage.\n"
        f"   7.3 Run existing tests related to the modified code to ensure you haven't broken anything.\n\n"
        f"8. FINAL REVIEW: Carefully re-read the problem description and compare your changes with the base commit {base_commit}.\n"
        f"   8.1 Ensure you've fully addressed all requirements.\n"
        f"   8.2 Run any tests in the repository related to:\n"
        f"     8.2.1 The issue you are fixing\n"
        f"     8.2.2 The files you modified\n"
        f"     8.2.3 The functions you changed\n"
        f"   8.3 If any tests fail, revise your implementation until all tests pass\n\n"
    )

    # Inject skill if available
    if skill_content:
        instruction += (
            f"\n<skill_guidance>\n"
            f"The following engineering guidance was derived from analyzing similar failed attempts. "
            f"Use it to inform your approach, but do NOT blindly follow it — verify everything against "
            f"the actual code:\n\n"
            f"{skill_content}\n"
            f"</skill_guidance>\n\n"
        )

    instruction += (
        f"Be thorough in your exploration, testing, and reasoning. "
        f"It's fine if your thinking process is lengthy - quality and completeness are more important than brevity."
    )
    return instruction


def get_oh_config(instance_data, llm_config, output_dir, max_iterations=100):
    image_name = instance_data.get('image_name', '')
    if not image_name:
        instance_id = instance_data.get('instance_id', 'unknown')
        encoded = instance_id.replace("__", "_1776_").lower()
        image_name = f"{DEFAULT_DOCKER_IMAGE_PREFIX}sweb.eval.x86_64.{encoded}:latest"

    sandbox_config = get_default_sandbox_config_for_eval()
    sandbox_config.base_container_image = image_name
    sandbox_config.enable_auto_lint = True
    sandbox_config.use_host_network = True
    sandbox_config.platform = 'linux/amd64'
    sandbox_config.runtime_startup_env_vars = {
    }

    config = OpenHandsConfig(
        default_agent='CodeActAgent',
        run_as_openhands=False,
        max_iterations=max_iterations,
        enable_browser=False,
        runtime=os.environ.get('RUNTIME', 'docker'),
        sandbox=sandbox_config,
        workspace_base=None,
        workspace_mount_path=None,
        workspace_mount_path_in_sandbox="/testbed",
    )

    instance_id = instance_data.get('instance_id', 'unknown')
    config.set_llm_config(
        update_llm_config_for_completions_logging(
            deepcopy(llm_config), output_dir, instance_id
        )
    )

    agent_config = AgentConfig(
        enable_jupyter=False,
        enable_browsing=False,
        enable_llm_editor=False,
        enable_mcp=False,
        enable_think=False,
        condenser=NoOpCondenserConfig(),
        enable_prompt_extensions=False,
    )
    config.set_agent_config(agent_config)
    return config


def initialize_oh_runtime(runtime, instance_data):
    instance_id = instance_data.get('instance_id', 'unknown')

    action = CmdRunAction(
        command=(
            f"echo 'export SWE_INSTANCE_ID={instance_id}' >> ~/.bashrc && "
            f"echo 'export PIP_CACHE_DIR=~/.cache/pip' >> ~/.bashrc && "
            f'echo "alias git=\'git --no-pager\'" >> ~/.bashrc && '
            f'git config --global core.pager "" && '
            f'git config --global diff.binary false'
        )
    )
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    assert_and_raise(obs.exit_code == 0, f'Failed to configure env: {str(obs)}')

    action = CmdRunAction(command='source ~/.bashrc')
    action.set_hard_timeout(600)
    runtime.run_action(action)

    action = CmdRunAction(command='cd /testbed')
    action.set_hard_timeout(60)
    obs = runtime.run_action(action)
    assert_and_raise(obs.exit_code == 0, f'Failed to cd to /testbed: {str(obs)}')

    action = CmdRunAction(
        command=(
            'if [ -d /opt/miniconda3 ]; then '
            '  . /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; '
            'fi'
        )
    )
    action.set_hard_timeout(600)
    runtime.run_action(action)

    action = CmdRunAction(command='cd /testbed && git reset --hard')
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    assert_and_raise(obs.exit_code == 0, f'Failed to git reset: {str(obs)}')

    action = CmdRunAction(
        command='for remote_name in $(git remote); do git remote remove "${remote_name}"; done'
    )
    action.set_hard_timeout(600)
    runtime.run_action(action)

    action = CmdRunAction(command='git rev-parse HEAD > /tmp/commit_id.txt')
    action.set_hard_timeout(60)
    runtime.run_action(action)

    action = CmdRunAction(command='export PAGER=cat')
    action.set_hard_timeout(60)
    runtime.run_action(action)


def extract_git_patch(runtime, instance_data):
    action = CmdRunAction(command='cd /testbed')
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    if obs.exit_code == -1:
        runtime.run_action(CmdRunAction(command='C-c'))
        action = CmdRunAction(command='cd /testbed')
        action.set_hard_timeout(600)
        obs = runtime.run_action(action)
    if obs.exit_code == -1:
        runtime.run_action(CmdRunAction(command='C-z'))
        action = CmdRunAction(command='cd /testbed')
        action.set_hard_timeout(600)
        obs = runtime.run_action(action)

    action = CmdRunAction(command='git config --global core.pager ""')
    action.set_hard_timeout(600)
    runtime.run_action(action)

    action = CmdRunAction(command='find . -type d -name .git -not -path "./.git"')
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    if isinstance(obs, CmdOutputObservation) and obs.exit_code == 0:
        for git_dir in [p for p in obs.content.strip().split('\n') if p]:
            runtime.run_action(CmdRunAction(command=f'rm -rf "{git_dir}"'))

    action = CmdRunAction(command='git add -A')
    action.set_hard_timeout(600)
    runtime.run_action(action)

    action = CmdRunAction(command='git reset HEAD tuna-apt.sh 2>/dev/null || true')
    action.set_hard_timeout(60)
    runtime.run_action(action)

    action = CmdRunAction(command=remove_binary_files_from_git())
    action.set_hard_timeout(600)
    runtime.run_action(action)

    base_commit = instance_data.get('base_commit', '')
    for attempt in range(5):
        if base_commit:
            action = CmdRunAction(
                command=f'git diff --no-color --cached {base_commit} -- . > /tmp/patch.diff'
            )
        else:
            action = CmdRunAction(
                command='git diff --no-color --cached -- . > /tmp/patch.diff'
            )
        action.set_hard_timeout(max(300 + 100 * attempt, 600))
        obs = runtime.run_action(action)
        if isinstance(obs, CmdOutputObservation) and obs.exit_code == 0:
            read_action = FileReadAction(path='/tmp/patch.diff')
            read_action.set_hard_timeout(600)
            read_obs = runtime.run_action(read_action)
            if isinstance(read_obs, FileReadObservation):
                return remove_binary_diffs(read_obs.content)
            elif isinstance(read_obs, ErrorObservation):
                action = CmdRunAction(command='cat /tmp/patch.diff')
                action.set_hard_timeout(600)
                obs = runtime.run_action(action)
                if isinstance(obs, CmdOutputObservation) and obs.exit_code == 0:
                    return remove_binary_diffs(obs.content)
        time.sleep(5)
    return ""


# ---------------------------------------------------------------------------
# Regrade: apply existing fix.patch and re-run tests (no agent)
# ---------------------------------------------------------------------------

def regrade_one_try(instance_id, instance_data, llm_config, try_dir):
    """Regrade a single try: apply its fix.patch, revert tests, apply pre_patch, run tests.
    Returns 0=pass, 1=fail, -99=infra error."""
    import base64

    patch_file = os.path.join(try_dir, "fix.patch")
    if not os.path.exists(patch_file):
        return -99

    with open(patch_file) as f:
        git_patch = f.read()
    if not git_patch.strip():
        return 1

    # Remove old grading/result to re-evaluate
    for fname in ["grading.json", "result.txt", "test_output.txt"]:
        old_f = os.path.join(try_dir, fname)
        if os.path.exists(old_f):
            os.remove(old_f)

    image_name = instance_data.get('image_name', '')
    if not image_name:
        encoded = instance_id.replace("__", "_1776_").lower()
        image_name = f"{DEFAULT_DOCKER_IMAGE_PREFIX}sweb.eval.x86_64.{encoded}:latest"

    sandbox_config = get_default_sandbox_config_for_eval()
    sandbox_config.base_container_image = image_name
    sandbox_config.enable_auto_lint = True
    sandbox_config.use_host_network = True
    sandbox_config.platform = 'linux/amd64'
    sandbox_config.runtime_startup_env_vars = {
    }

    config = OpenHandsConfig(
        default_agent='CodeActAgent',
        run_as_openhands=False,
        max_iterations=10,
        enable_browser=False,
        runtime=os.environ.get('RUNTIME', 'docker'),
        sandbox=sandbox_config,
        workspace_base=None,
        workspace_mount_path=None,
        workspace_mount_path_in_sandbox="/testbed",
    )
    config.set_llm_config(deepcopy(llm_config))
    agent_config = AgentConfig(
        enable_jupyter=False,
        enable_browsing=False,
        enable_llm_editor=False,
        enable_mcp=False,
        enable_think=False,
        condenser=NoOpCondenserConfig(),
        enable_prompt_extensions=False,
    )
    config.set_agent_config(agent_config)

    runtime = None
    try:
        runtime = create_runtime(config)
        call_async_from_sync(runtime.connect)
        initialize_oh_runtime(runtime, instance_data)

        # Apply the existing fix.patch
        if not git_patch.endswith('\n'):
            git_patch += '\n'
        patch_b64 = base64.b64encode(git_patch.encode()).decode()
        action = CmdRunAction(command=f"echo '{patch_b64}' | base64 -d > /tmp/fix.patch")
        action.set_hard_timeout(60)
        runtime.run_action(action)

        action = CmdRunAction(
            command='cd /testbed && git apply /tmp/fix.patch 2>&1 || git apply --3way /tmp/fix.patch 2>&1'
        )
        action.set_hard_timeout(300)
        obs = runtime.run_action(action)
        apply_ec = obs.exit_code if hasattr(obs, 'exit_code') else -1
        if apply_ec != 0:
            logger.warning(f"[{instance_id}] regrade: git apply failed (ec={apply_ec})")

        # Run tests with the fixed run_tests_in_runtime (revert + base64)
        test_status = run_tests_in_runtime(runtime, instance_data, try_dir)
        return test_status

    except Exception as e:
        logger.error(f"[{instance_id}] regrade error: {e}")
        import traceback; traceback.print_exc()
        return -99
    finally:
        if runtime:
            try:
                runtime.close()
            except Exception:
                pass


def regrade_instance(instance_id, instance_data, llm_config, output_dir, max_tries=5):
    """Regrade all tries for an instance. Returns (instance_id, passed)."""
    inst_root = os.path.join(output_dir, instance_id)
    if not os.path.isdir(inst_root):
        return (instance_id, False)

    for t in range(max_tries):
        try_dir = os.path.join(inst_root, f"try_{t}")
        patch_file = os.path.join(try_dir, "fix.patch")
        if not os.path.exists(patch_file):
            continue

        infra_retries = 0
        while infra_retries < MAX_INFRA_RETRIES:
            result = regrade_one_try(instance_id, instance_data, llm_config, try_dir)
            if result == 0:
                logger.info(f"[{instance_id}] regrade PASSED on try_{t}")
                return (instance_id, True)
            elif result == -99:
                infra_retries += 1
                logger.warning(f"[{instance_id}] regrade infra retry {infra_retries}")
                time.sleep(10)
            else:
                break
        import gc; gc.collect()

    return (instance_id, False)



def _quote_test_id_in_cmd(cmd):
    """Quote the pytest test ID argument to protect shell special chars like <, >, *, [, etc."""
    import re as _re_q
    m = _re_q.search(r'(\S*::\S*)', cmd)
    if not m:
        return cmd
    start = m.start(0)
    test_id = cmd[start:].rstrip()
    prefix = cmd[:start]
    quoted_id = "'" + test_id.replace("'", "'\\''") + "'"
    return prefix + quoted_id


def run_tests_in_runtime(runtime, instance_data, save_dir):
    """Fixed version: reverts test files to base commit before applying pre_patch."""
    import base64
    import re as _re
    sys.path.append(os.environ.get("FAILFORGE_DEPS_DIR", "./deps"))
    try:
        from swegym.harness.constants import MAP_REPO_VERSION_TO_SPECS, NON_TEST_EXTS, TestStatus
        from swegym.harness.log_parsers import MAP_REPO_TO_PARSER
        from swegym.harness.test_spec import make_test_command as _swegym_make_test_command
        _SWEGYM_PARSER = True
    except Exception:
        from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS, NON_TEST_EXTS, TestStatus
        from swebench.harness.log_parsers.python import MAP_REPO_TO_PARSER_PY as MAP_REPO_TO_PARSER
        _SWEGYM_PARSER = False

    result_file = os.path.join(save_dir, "result.txt")
    test_output_file = os.path.join(save_dir, "test_output.txt")
    grading_file = os.path.join(save_dir, "grading.json")
    os.makedirs(save_dir, exist_ok=True)

    repo = instance_data.get("repo", "")
    version = str(instance_data.get("version", ""))

    spec = MAP_REPO_VERSION_TO_SPECS.get(repo.lower(), {}).get(version, {})
    test_cmd_prefix = spec.get("test_cmd", "")
    use_exec_cmd_grading = not test_cmd_prefix

    if use_exec_cmd_grading:
        logger.info(f"No TestSpec for repo={repo} version={version}, using exec-cmd grading (SWE-gym mode)")
    else:
        logger.info(f"Using TestSpec grading for repo={repo} version={version}")

    pre_patch = instance_data.get("pre_patch", "")

    if not use_exec_cmd_grading:
        if _SWEGYM_PARSER:
            _inst_for_cmd = {
                "repo": repo,
                "version": version,
                "test_patch": pre_patch,
                "instance_id": instance_data.get("instance_id", ""),
            }
            try:
                _test_command_from_swegym = _swegym_make_test_command(_inst_for_cmd)
            except Exception as e:
                logger.error(f"make_test_command failed: {e}, falling back to directives")
                _test_command_from_swegym = None
        else:
            _test_command_from_swegym = None

        if not _test_command_from_swegym:
            diff_pat = r"diff --git a/.* b/(.*)"
            directives = _re.findall(diff_pat, pre_patch)
            directives = [d for d in directives if not any(d.endswith(ext) for ext in NON_TEST_EXTS)]
            if repo == "django/django":
                directives_transformed = []
                for d in directives:
                    d = d[:-len(".py")] if d.endswith(".py") else d
                    d = d[len("tests/"):] if d.startswith("tests/") else d
                    d = d.replace("/", ".")
                    directives_transformed.append(d)
                directives = directives_transformed
            if not directives:
                logger.error(f"No test directives extracted from pre_patch")
                with open(result_file, 'w') as fp:
                    fp.write('1')
                return 1

    action = CmdRunAction(command='cd /testbed')
    action.set_hard_timeout(60)
    runtime.run_action(action)

    # === FIX: Revert test files to base commit before applying pre_patch ===
    if pre_patch:
        if not pre_patch.endswith('\n'):
            pre_patch += '\n'
        patch_b64 = base64.b64encode(pre_patch.encode()).decode()
        action = CmdRunAction(
            command=f"echo '{patch_b64}' | base64 -d > /tmp/test.patch"
        )
        action.set_hard_timeout(60)
        runtime.run_action(action)

        # Revert test files touched by pre_patch to base commit state (skip renamed files)
        revert_cmd = (
            'cd /testbed && '
            'commit_id=$(cat /tmp/commit_id.txt) && '
            'files_to_revert=$(grep "^diff --git a/" /tmp/test.patch | grep -v "rename" | sed "s/diff --git a\\///g" | cut -d" " -f1) && '
            'rename_files=$(grep -A2 "^diff --git a/" /tmp/test.patch | grep "^rename " | sed "s/rename .* //") && '
            'for rf in $rename_files; do files_to_revert=$(echo "$files_to_revert" | grep -v "$rf"); done && '
            'existing_files=$(echo "$files_to_revert" | xargs -I {} sh -c \'if [ -f "{}" ]; then echo "{}"; fi\' | tr \'\\n\' \' \') && '
            'non_existing_files=$(echo "$files_to_revert" | xargs -I {} sh -c \'if [ ! -f "{}" ]; then echo "{}"; fi\' | tr \'\\n\' \' \') && '
            '(( [ -n "$existing_files" ] && git checkout $commit_id -- $existing_files ) || true) && '
            '(( [ -n "$non_existing_files" ] && git rm -f $non_existing_files ) || true)'
        )
        action = CmdRunAction(command=revert_cmd)
        action.set_hard_timeout(120)
        obs = runtime.run_action(action)
        if hasattr(obs, 'exit_code') and obs.exit_code != 0:
            logger.warning(f"Test file revert returned non-zero: {getattr(obs, 'content', '')[:200]}")

        # Apply test patch - split by file for robustness
        import re as _re_split
        file_patches = _re_split.split(r'(?=^diff --git )', pre_patch, flags=_re_split.MULTILINE)
        file_patches = [p for p in file_patches if p.strip()]

        for fp in file_patches:
            fp_b64 = base64.b64encode(fp.encode()).decode()
            action = CmdRunAction(command=f"echo '{fp_b64}' | base64 -d > /tmp/single_patch.patch && cd /testbed && git apply /tmp/single_patch.patch 2>/dev/null || git apply --3way /tmp/single_patch.patch 2>/dev/null || true")
            action.set_hard_timeout(60)
            runtime.run_action(action)

    # Re-install if needed
    install_cmd = spec.get("install", "")
    if install_cmd:
        full_install = f"source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && cd /testbed && {install_cmd}"
        action = CmdRunAction(command=full_install)
        action.set_hard_timeout(600)
        runtime.run_action(action)

    f2p = list(instance_data.get("FAIL_TO_PASS", []))
    p2p = list(instance_data.get("PASS_TO_PASS", []))
    test_output_parts = []

    # Fix truncated test IDs: collect all nodes, then prefix-match
    if use_exec_cmd_grading:
        has_truncated = any("[" in c and not c.rstrip().endswith("]") for c in f2p + p2p)
        if has_truncated:
            # Collect all test files involved
            test_files = set()
            for cmd in f2p + p2p:
                parts = cmd.split()
                for p in parts:
                    if "::" in p and "/" in p:
                        test_files.add(p.split("::")[0])
                        break
            
            # Run pytest --collect-only on those files
            collected_nodes = set()
            for tf in test_files:
                collect_cmd = f"cd /testbed && source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && pytest --collect-only -q {tf} 2>/dev/null | grep '::' > /tmp/_collected_nodes.txt"
                action = CmdRunAction(command=collect_cmd)
                action.set_hard_timeout(120)
                runtime.run_action(action)
                read_action = FileReadAction(path="/tmp/_collected_nodes.txt")
                read_action.set_hard_timeout(30)
                obs = runtime.run_action(read_action)
                if isinstance(obs, FileReadObservation) and obs.content:
                    for line in obs.content.split("\n"):
                        line = line.strip()
                        if "::" in line and not line.startswith("<"):
                            collected_nodes.add(line)
                else:
                    action = CmdRunAction(command="cat /tmp/_collected_nodes.txt")
                    action.set_hard_timeout(30)
                    obs = runtime.run_action(action)
                    if isinstance(obs, CmdOutputObservation) and obs.content:
                        for line in obs.content.split("\n"):
                            line = line.strip()
                            if "::" in line and not line.startswith("<"):
                                collected_nodes.add(line)

            if collected_nodes:
                logger.info(f"Collected {len(collected_nodes)} test nodes for matching")

                def fix_truncated_cmd(cmd):
                    if "[" not in cmd or cmd.rstrip().endswith("]"):
                        return [cmd]
                    import re as _re_fix
                    m = _re_fix.search(r'(\S+::\S*\[)', cmd)
                    if not m:
                        return [cmd]
                    match_start = m.start(1)
                    truncated_id = cmd[match_start:].rstrip()
                    cmd_prefix = cmd[:match_start]

                    matches = [n for n in collected_nodes if n.startswith(truncated_id)]
                    if matches:
                        return [cmd_prefix + m for m in matches]


                    # Progressive shortening: strip trailing chars one by one
                    # Handles nested brackets like 'timestamp[ms,' where real node is 'timestamp[ms]'
                    bracket_pos = truncated_id.rfind("[")
                    if bracket_pos > 0:
                        shortened = truncated_id
                        while len(shortened) > bracket_pos + 1:
                            shortened = shortened[:-1]
                            short_matches = [n for n in collected_nodes if n.startswith(shortened)]
                            if short_matches:
                                return [cmd_prefix + m for m in short_matches]

                    method_id = truncated_id.split("[")[0]
                    method_matches = [n for n in collected_nodes if n.startswith(method_id + "[")]
                    if method_matches:
                        return [cmd_prefix + m for m in method_matches]

                    logger.error(f"UNMATCHED truncated test ID: {truncated_id}")
                    return []

                unmatched_f2p = 0
                unmatched_p2p = 0
                new_f2p = []
                for cmd in f2p:
                    fixed = fix_truncated_cmd(cmd)
                    if not fixed:
                        unmatched_f2p += 1
                        new_f2p.append(cmd)
                    else:
                        new_f2p.extend(fixed)
                new_p2p = []
                for cmd in p2p:
                    fixed = fix_truncated_cmd(cmd)
                    if not fixed:
                        unmatched_p2p += 1
                        new_p2p.append(cmd)
                    else:
                        new_p2p.extend(fixed)

                if unmatched_f2p or unmatched_p2p:
                    logger.error(f"UNMATCHED truncated tests: F2P={unmatched_f2p}, P2P={unmatched_p2p} (collected {len(collected_nodes)} nodes)")

                logger.info(f"Fixed test IDs: F2P {len(f2p)}->{len(new_f2p)}, P2P {len(p2p)}->{len(new_p2p)}")
                f2p = new_f2p
                p2p = new_p2p

    if use_exec_cmd_grading:
        f2p_success = []
        f2p_failure = []
        for i, cmd in enumerate(f2p):
            logger.info(f"Running F2P[{i}/{len(f2p)}]: {cmd[-120:]}")
            # Use base64 to avoid shell escaping issues with special chars in test IDs
            import base64 as _b64
            quoted_cmd = _quote_test_id_in_cmd(cmd)
            cmd_b64 = _b64.b64encode(quoted_cmd.encode()).decode()
            action = CmdRunAction(command=f"echo '{cmd_b64}' | base64 -d > /tmp/_test_cmd.sh && cd /testbed && bash /tmp/_test_cmd.sh")
            action.set_hard_timeout(600)
            obs = runtime.run_action(action)
            ec = obs.exit_code if isinstance(obs, CmdOutputObservation) else 1
            out = obs.content if hasattr(obs, 'content') else str(obs)
            test_output_parts.append(f"=== F2P[{i}] exit={ec} ===\n{out}")
            if ec == 0:
                f2p_success.append(cmd)
            else:
                f2p_failure.append(cmd)

        p2p_success = []
        p2p_failure = []
        for i, cmd in enumerate(p2p):
            if i < 5 or i % 50 == 0:
                logger.info(f"Running P2P[{i}/{len(p2p)}]: {cmd[-120:]}")
            quoted_cmd = _quote_test_id_in_cmd(cmd)
            cmd_b64 = _b64.b64encode(quoted_cmd.encode()).decode()
            action = CmdRunAction(command=f"echo '{cmd_b64}' | base64 -d > /tmp/_test_cmd.sh && cd /testbed && bash /tmp/_test_cmd.sh")
            action.set_hard_timeout(600)
            obs = runtime.run_action(action)
            ec = obs.exit_code if isinstance(obs, CmdOutputObservation) else 1
            out = obs.content if hasattr(obs, 'content') else str(obs)
            test_output_parts.append(f"=== P2P[{i}] exit={ec} ===\n{out}")
            if ec == 0:
                p2p_success.append(cmd)
            else:
                p2p_failure.append(cmd)

        test_output = "\n".join(test_output_parts)
        with open(test_output_file, 'w', encoding='utf-8') as fp:
            fp.write(test_output)

    else:
        if _test_command_from_swegym:
            test_command = _test_command_from_swegym
        else:
            test_command = " ".join([test_cmd_prefix] + directives)
        full_cmd = f"source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && cd /testbed && {test_command}"

        logger.info(f"Running test command: {test_command[:200]}")
        action = CmdRunAction(command=full_cmd)
        action.set_hard_timeout(1800)
        obs = runtime.run_action(action)

        test_output = obs.content if hasattr(obs, 'content') else str(obs)
        exit_code = obs.exit_code if isinstance(obs, CmdOutputObservation) else 1

        with open(test_output_file, 'w', encoding='utf-8') as fp:
            fp.write(test_output)

        log_parser = MAP_REPO_TO_PARSER.get(repo.lower())
        if not log_parser:
            logger.error(f"No log parser for repo={repo}")
            with open(result_file, 'w') as fp:
                fp.write(str(exit_code))
            return 1 if exit_code != 0 else 0

        class MinimalTestSpec:
            def __init__(self, repo, version, instance_id):
                self.repo = repo
                self.version = version
                self.instance_id = instance_id

        test_spec = MinimalTestSpec(repo, version, instance_data.get("instance_id", ""))
        if _SWEGYM_PARSER:
            status_map = log_parser(test_output)
        else:
            status_map = log_parser(test_output, test_spec)

        def _node_id(cmd):
            m = _re.search(r'(\S*::\S*)', cmd)
            return m.group(1) if m else cmd.strip()

        f2p_success = []
        f2p_failure = []
        for tc in f2p:
            nid = _node_id(tc)
            if nid in status_map and status_map[nid] == TestStatus.PASSED.value:
                f2p_success.append(tc)
            else:
                f2p_failure.append(tc)

        p2p_success = []
        p2p_failure = []
        for tc in p2p:
            nid = _node_id(tc)
            if nid not in status_map or status_map[nid] == TestStatus.PASSED.value:
                p2p_success.append(tc)
            else:
                p2p_failure.append(tc)

    resolved = len(f2p_failure) == 0 and len(p2p_failure) == 0

    grading_result = {
        "resolved": resolved,
        "f2p_success": f2p_success,
        "f2p_failure": f2p_failure,
        "p2p_success": p2p_success,
        "p2p_failure": p2p_failure,
        "status_map_size": len(status_map) if not use_exec_cmd_grading else 0,
        "test_exit_code": exit_code if not use_exec_cmd_grading else -1,
        "grading_mode": "exec_cmd" if use_exec_cmd_grading else "testspec",
    }

    with open(grading_file, 'w', encoding='utf-8') as fp:
        json.dump(grading_result, fp, ensure_ascii=False, indent=2)

    with open(result_file, 'w', encoding='utf-8') as fp:
        fp.write('0' if resolved else '1')

    logger.info(f"Grading: resolved={resolved}, f2p={len(f2p_success)}/{len(f2p)}, p2p_fail={len(p2p_failure)}/{len(p2p)}")
    return 0 if resolved else 1


# ---------------------------------------------------------------------------
# Core: run one trajectory attempt with skill
# ---------------------------------------------------------------------------

def run_trajectory_eval(
    instance_id, instance_data, llm_config, try_time, save_dir,
    skill_content=None, max_iterations=100,
):
    """Run one OH attempt with optional skill. Returns 0=pass, 1=fail, -99=infra retry."""
    result_file = os.path.join(save_dir, 'result.txt')
    if os.path.exists(result_file):
        try:
            with open(result_file) as f:
                return int(f.read().strip())
        except Exception:
            pass

    if os.path.isdir(save_dir):
        import shutil
        logger.info(f"[{instance_id}] cleaning incomplete try_{try_time}")
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    config = get_oh_config(instance_data, llm_config, save_dir, max_iterations)
    config.save_trajectory_path = os.path.join(save_dir, "oh_trajectory.json")

    runtime = None
    try:
        runtime = create_runtime(config)
        call_async_from_sync(runtime.connect)

        initialize_oh_runtime(runtime, instance_data)

        task_desc = build_task_instruction(instance_data, skill_content=skill_content)
        message_action = MessageAction(content=task_desc)

        state = asyncio.run(
            run_controller(
                config=config,
                initial_user_action=message_action,
                runtime=runtime,
                fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN.get('CodeActAgent'),
            )
        )

        if state and is_fatal_evaluation_error(state.last_error):
            logger.error(f"[{instance_id}] Fatal error: {state.last_error}")
            return -99

        git_patch = extract_git_patch(runtime, instance_data)
        patch_file = os.path.join(save_dir, 'fix.patch')
        with open(patch_file, 'w') as f:
            f.write(git_patch)

        if state:
            histories = [event_to_dict(event) for event in state.history]
            traj_file = os.path.join(save_dir, 'trajectory.json')
            with open(traj_file, 'w') as f:
                json.dump(histories, f, ensure_ascii=False, default=str)
            metrics = get_metrics(state)
            metrics_file = os.path.join(save_dir, 'metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, ensure_ascii=False, default=str)

        test_status = run_tests_in_runtime(runtime, instance_data, save_dir)
        return test_status

    except EvalException as e:
        logger.error(f"[{instance_id}] EvalException: {e}")
        return -99
    except Exception as e:
        logger.error(f"[{instance_id}] error: {e}")
        import traceback; traceback.print_exc()
        return -99
    finally:
        if runtime:
            try:
                runtime.close()
            except Exception:
                pass


def run_eval_instance(instance_id, instance_data, llm_config, output_dir,
                      skill_content=None, max_tries=5, max_iterations=100):
    """Run eval on one instance with skill, up to max_tries."""
    inst_root = os.path.join(output_dir, instance_id)
    os.makedirs(inst_root, exist_ok=True)

    start_try = 0
    for t in range(max_tries):
        try_dir = os.path.join(inst_root, f"try_{t}")
        grading_file = os.path.join(try_dir, "grading.json")
        result_file = os.path.join(try_dir, "result.txt")
        if os.path.isdir(try_dir):
            if os.path.exists(grading_file):
                try:
                    with open(result_file) as rf:
                        if int(rf.read().strip()) == 0:
                            return (instance_id, True)
                except Exception:
                    pass
                start_try = t + 1
            else:
                import shutil
                shutil.rmtree(try_dir, ignore_errors=True)
                start_try = t
                break
        else:
            start_try = t
            break

    if start_try >= max_tries:
        return (instance_id, False)

    for try_time in range(start_try, max_tries):
        save_dir = os.path.join(inst_root, f"try_{try_time}")
        infra_retries = 0
        result = 1
        while infra_retries < MAX_INFRA_RETRIES:
            result = run_trajectory_eval(
                instance_id, instance_data, llm_config,
                try_time, save_dir, skill_content=skill_content,
                max_iterations=max_iterations,
            )
            if result == 0:
                return (instance_id, True)
            elif result == -99:
                infra_retries += 1
                logger.warning(f"[{instance_id}] infra retry {infra_retries}/{MAX_INFRA_RETRIES}")
                time.sleep(10)
                continue
            else:
                break
        if result == 0:
            return (instance_id, True)
        import gc; gc.collect()

    return (instance_id, False)


# ---------------------------------------------------------------------------
# Scan failed instances
# ---------------------------------------------------------------------------

def scan_failed_instances(original_run_dir, max_tries=5):
    """Find instances where all tries failed."""
    failed = []
    if not os.path.isdir(original_run_dir):
        return failed
    for instance_id in os.listdir(original_run_dir):
        inst_dir = os.path.join(original_run_dir, instance_id)
        if not os.path.isdir(inst_dir):
            continue
        all_failed = True
        has_any_result = False
        for t in range(max_tries):
            rf = os.path.join(inst_dir, f"try_{t}", "result.txt")
            if os.path.exists(rf):
                has_any_result = True
                try:
                    with open(rf) as f:
                        if int(f.read().strip()) == 0:
                            all_failed = False
                            break
                except Exception:
                    pass
            else:
                # Not all tries completed yet
                all_failed = False
                break
        if all_failed and has_any_result:
            failed.append(instance_id)
    return sorted(failed)


# ---------------------------------------------------------------------------
# Pre-pull
# ---------------------------------------------------------------------------

def pre_pull_image(image_name, instance_id):
    try:
        rc = subprocess.run(["docker", "pull", image_name], capture_output=True, timeout=900)
        return rc.returncode == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SWE-gym OH Eval with Skill Augmentation")
    parser.add_argument("--original-run-dir",
                        default="./runs/initial_rft")
    parser.add_argument("--output-dir",
                        default="./runs/failforge_recovered")
    parser.add_argument("--skill-dir",
                        default="./runs/skills")
    parser.add_argument("--leak-history-dir",
                        default="./runs/leak_history")
    parser.add_argument("--skip-leak-judge", action="store_true",
                        help="Skip leak detection, keep all generated skills")
    parser.add_argument("--no-gold-patch", action="store_true",
                        help="Do NOT expose the gold correct.patch to the skill-gen agent: "
                             "omit it from the workspace, use the no-patch prompt, and skip "
                             "leak-judge (nothing to leak against).")
    parser.add_argument("--parquet",
                        default="./data/swe_gym.parquet")
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--max-pulls", type=int, default=5)
    parser.add_argument("--max-tries", type=int, default=5)
    parser.add_argument("--max-skill-retries", type=int, default=3,
                        help="Maximum skill generation attempts, including the first "
                             "(default: %(default)s). Stop when the leak judge passes.")
    parser.add_argument("--instance-list-file", default="",
                        help="If set, restrict work to instance ids listed in this file "
                             "(one per line).")
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--original-max-tries", type=int, default=5,
                        help="How many tries the original eval did")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:19878/v1")
    parser.add_argument("--llm-model", default="openai/Kimi-K2.6")
    parser.add_argument("--llm-api-key", default="sk-no-key-required")
    parser.add_argument("--skill-only", action="store_true",
                        help="Only generate skills, skip trajectory eval")
    parser.add_argument("--regrade", action="store_true",
                        help="Regrade only: skip agent, apply existing fix.patch and re-run tests")
    parser.add_argument("--single-instance", default="")
    parser.add_argument("--skip-health-check", action="store_true")
    parser.add_argument("--pool-mode", action="store_true")
    parser.add_argument("--pool-dir", default="")
    parser.add_argument("--worker-id", default="")
    args = parser.parse_args()

    # Load parquet
    logger.info(f"Loading parquet: {args.parquet}")
    df = pd.read_parquet(args.parquet)
    parquet_data = {}
    for _, row in df.iterrows():
        d = row.to_dict()
        parquet_data[d["instance_id"]] = d
    logger.info(f"Loaded {len(parquet_data)} instances from parquet")

    # Create directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.skill_dir, exist_ok=True)
    os.makedirs(args.leak_history_dir, exist_ok=True)

    # LLM config (shared for skill generation and eval)
    llm_config = build_llm_config(args.llm_base_url, args.llm_model, args.llm_api_key)

    # Workspace base for skill gen agent (prepare data dirs here)
    skill_workspace_base = os.path.join(args.skill_dir, "_workspaces")
    os.makedirs(skill_workspace_base, exist_ok=True)

    # ===== REGRADE MODE =====
    if args.regrade:
        logger.info(f"REGRADE MODE: re-running tests on existing fix.patch in {args.output_dir}")
        # Find all instances that have fix.patch but haven't passed yet
        regrade_ids = []
        if args.single_instance:
            regrade_ids = [args.single_instance]
        else:
            for iid in sorted(os.listdir(args.output_dir)):
                inst_dir = os.path.join(args.output_dir, iid)
                if not os.path.isdir(inst_dir):
                    continue
                # Skip already passed
                passed = False
                has_patch = False
                for t in range(args.max_tries):
                    try_dir = os.path.join(inst_dir, f"try_{t}")
                    if os.path.exists(os.path.join(try_dir, "fix.patch")):
                        has_patch = True
                    rf = os.path.join(try_dir, "result.txt")
                    if os.path.exists(rf):
                        try:
                            with open(rf) as f:
                                if int(f.read().strip()) == 0:
                                    passed = True
                                    break
                        except Exception:
                            pass
                if has_patch and not passed:
                    regrade_ids.append(iid)

        regrade_ids = [iid for iid in regrade_ids if iid in parquet_data]
        logger.info(f"Regrading {len(regrade_ids)} instances")

        if not regrade_ids:
            logger.info("Nothing to regrade.")
            return

        completed = 0
        passed_count = 0

        def _regrade_worker(iid):
            idata = parquet_data[iid]
            image_name = idata.get("image_name", "")
            if image_name:
                pre_pull_image(image_name, iid)
            return regrade_instance(iid, idata, llm_config, args.output_dir, args.max_tries)

        logger.info(f"Starting regrade: {len(regrade_ids)} instances, {args.max_workers} workers")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(_regrade_worker, iid): iid for iid in regrade_ids}
            for fut in concurrent.futures.as_completed(futures):
                iid = futures[fut]
                try:
                    _, passed = fut.result(timeout=28800)
                    if passed:
                        passed_count += 1
                except Exception as e:
                    logger.error(f"[{iid}] regrade exception: {e}")
                completed += 1
                if completed % 10 == 0:
                    logger.info(f"Regrade progress: {completed}/{len(regrade_ids)}, passed={passed_count}")

        logger.info(f"Regrade done: {completed}/{len(regrade_ids)}, newly passed={passed_count}")
        return

    # Find failed instances
    if args.single_instance:
        failed_ids = [args.single_instance]
    else:
        logger.info(f"Scanning failed instances in {args.original_run_dir}...")
        failed_ids = scan_failed_instances(args.original_run_dir, args.original_max_tries)
        logger.info(f"Found {len(failed_ids)} instances that failed all {args.original_max_tries} tries")

    # Filter to those in parquet
    failed_ids = [iid for iid in failed_ids if iid in parquet_data]
    logger.info(f"After parquet filter: {len(failed_ids)} instances")

    # Skip already completed in output dir
    pending = []
    for iid in failed_ids:
        # Check if already passed or all tried in output dir
        inst_root = os.path.join(args.output_dir, iid)
        passed = False
        all_tried = True
        for t in range(args.max_tries):
            rf = os.path.join(inst_root, f"try_{t}", "result.txt")
            if os.path.exists(rf):
                try:
                    with open(rf) as f:
                        if int(f.read().strip()) == 0:
                            passed = True
                            break
                except Exception:
                    pass
            else:
                all_tried = False
        if not passed and not all_tried:
            pending.append(iid)

    logger.info(f"Pending (not yet complete in output): {len(pending)}")

    # Optional: restrict the work set to an explicit instance-id list (one per line).
    if args.instance_list_file:
        with open(args.instance_list_file) as f:
            wanted = {l.strip() for l in f if l.strip()}
        before = len(pending)
        pending = [i for i in pending if i in wanted]
        logger.info(
            f"[instance-list] restricted to {len(pending)} ids "
            f"(from {before} pending; {len(wanted)} listed)"
        )

    if not pending and not args.pool_mode:
        logger.info("Nothing to do.")
        return

    # Process instances
    def _attempt_skill(instance_id, instance_data, original_traj_dir):
        """One skill gen + leak judge attempt. Returns 'clean' | 'leaked' | 'nogen'.
        On a completed judge, overwrites leak_history/<id>/{SKILL.md,judge_result.json}."""
        skill_file = os.path.join(args.skill_dir, instance_id, "SKILL.md")
        ok = generate_skill(
            instance_id, instance_data, original_traj_dir,
            args.skill_dir, llm_config, skill_workspace_base,
            no_gold_patch=args.no_gold_patch,
        )
        if not ok or not os.path.exists(skill_file):
            return "nogen"
        with open(skill_file) as f:
            skill_content = f.read()
        # In no-gold-patch mode there is no gold patch to leak against; always clean.
        if args.skip_leak_judge or args.no_gold_patch:
            return "clean"
        gold_patch = instance_data.get("patch", "")
        if not gold_patch:
            return "clean"
        is_leaked, reason = judge_skill_leak(skill_content, gold_patch)
        leak_dir = os.path.join(args.leak_history_dir, instance_id)
        os.makedirs(leak_dir, exist_ok=True)
        with open(os.path.join(leak_dir, "SKILL.md"), "w") as f:
            f.write(skill_content)
        with open(os.path.join(leak_dir, "judge_result.json"), "w") as f:
            json.dump({"leak": is_leaked, "reason": reason}, f, ensure_ascii=False)
        return "leaked" if is_leaked else "clean"

    def process_one(instance_id):
        instance_data = parquet_data[instance_id]
        original_traj_dir = os.path.join(args.original_run_dir, instance_id)

        # Step 1+2: Generate skill, leak-judge, retry up to --max-skill-retries until clean.
        skill_file = os.path.join(args.skill_dir, instance_id, "SKILL.md")
        if not os.path.exists(skill_file):
            got_clean = False
            for attempt in range(max(1, args.max_skill_retries)):
                status = _attempt_skill(instance_id, instance_data, original_traj_dir)
                if status == "clean":
                    logger.info(f"[{instance_id}] Skill CLEAN (attempt {attempt + 1})")
                    got_clean = True
                    break
                logger.info(f"[{instance_id}] skill attempt {attempt + 1} -> {status}; retrying")
                # Wipe the dir so generate_skill's "skip if SKILL.md exists" guard
                # cannot short-circuit the next attempt (also clears skill_gen_* leftovers).
                shutil.rmtree(os.path.join(args.skill_dir, instance_id), ignore_errors=True)
            if not got_clean:
                logger.info(
                    f"[{instance_id}] gave up after {max(1, args.max_skill_retries)} skill attempts"
                )
                return (instance_id, False)

        # Step 3: Run OH eval with skill
        if args.skill_only:
            return (instance_id, True)

        skill_file = os.path.join(args.skill_dir, instance_id, "SKILL.md")
        if not os.path.exists(skill_file):
            logger.warning(f"[{instance_id}] No skill file, skipping eval")
            return (instance_id, False)

        with open(skill_file) as f:
            skill_content = f.read()

        # Pre-pull image
        image_name = instance_data.get("image_name", "")
        if image_name:
            pre_pull_image(image_name, instance_id)

        return run_eval_instance(
            instance_id, instance_data, llm_config, args.output_dir,
            skill_content=skill_content, max_tries=args.max_tries,
            max_iterations=args.max_iterations,
        )

    # ===== POOL MODE =====
    if args.pool_mode:
        tp = _init_task_pool()
        tp.init_pool_paths(args.pool_dir)
        worker_id = args.worker_id or f"host_{os.uname().nodename}"

        # Auto-seed pool if empty
        summary = tp.pool_summary()
        total_tasks = sum(summary.values())
        if total_tasks == 0 or summary.get("pending", 0) == 0:
            logger.info(f"[pool] Pool empty ({summary}), seeding with {len(pending)} failed instances...")
            rows = [{"dataset": "swe_gym_skill", "instance": iid} for iid in pending]
            added = tp.add_tasks(rows, dedup=True)
            logger.info(f"[pool] Seeded {added} tasks")

        summary = tp.pool_summary()
        logger.info(f"[pool] worker={worker_id} pool={summary}")

        pull_sem = Semaphore(args.max_pulls)
        ready_queue = Queue()
        pool_drained = Event()

        def puller():
            empty_streak = 0
            while True:
                while ready_queue.qsize() >= 1 * args.max_workers:
                    time.sleep(10)
                try:
                    row = tp.claim_one(worker_id, dataset="swe_gym_skill")
                except Exception as e:
                    logger.warning(f"[pool] claim_one error: {e}")
                    time.sleep(5)
                    continue
                if row is None:
                    empty_streak += 1
                    if empty_streak >= 5:
                        logger.info("[pool] drained after 5 empty claims")
                        break
                    time.sleep(30)
                    continue
                empty_streak = 0
                iid = row["instance"]
                if iid not in parquet_data:
                    logger.warning(f"[pool] {iid}: not in parquet, skipping")
                    tp.mark_done_one(iid, 0, worker_id)
                    continue
                # Pre-pull image
                idata = parquet_data[iid]
                image_name = idata.get("image_name", "")
                if image_name:
                    pulled = False
                    with pull_sem:
                        for attempt in range(3):
                            if pre_pull_image(image_name, iid):
                                pulled = True
                                break
                            time.sleep(5)
                    if not pulled:
                        logger.error(f"[pool] {iid}: docker pull failed")
                        tp.mark_done_one(iid, 1, worker_id)
                        continue
                ready_queue.put(iid)
            pool_drained.set()

        pull_thread = Thread(target=puller, daemon=True)
        pull_thread.start()

        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            active = {}
            while True:
                while len(active) < args.max_workers:
                    try:
                        iid = ready_queue.get(timeout=1)
                    except Exception:
                        if pool_drained.is_set() and ready_queue.empty():
                            break
                        continue
                    fut = executor.submit(process_one, iid)
                    active[fut] = iid

                if not active:
                    if pool_drained.is_set() and ready_queue.empty():
                        break
                    time.sleep(0.5)
                    continue

                done, _ = concurrent.futures.wait(
                    active.keys(), timeout=5,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    iid_done = active.get(fut)
                    try:
                        _, passed = fut.result(timeout=28800)
                        rc = 0 if passed else 1
                    except Exception as e:
                        logger.error(f"[pool] {iid_done} failed: {e}")
                        rc = 1
                    if iid_done:
                        try:
                            tp.mark_done_one(iid_done, rc, worker_id)
                        except Exception as e2:
                            logger.error(f"[pool] mark_done {iid_done}: {e2}")
                    completed += 1
                    del active[fut]

                if completed > 0 and completed % 10 == 0:
                    s = tp.pool_summary()
                    logger.info(f"[pool] completed={completed} pool={s} active={len(active)} queue={ready_queue.qsize()}")

        logger.info(f"[pool] worker {worker_id} done. completed={completed}")
        return

    # ===== BATCH MODE (no pool) =====
    completed = 0
    passed_count = 0
    pull_sem = Semaphore(args.max_pulls)

    logger.info(f"Starting: {len(pending)} instances, {args.max_workers} workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(process_one, iid): iid for iid in pending}
        for fut in concurrent.futures.as_completed(futures):
            iid = futures[fut]
            try:
                _, passed = fut.result(timeout=28800)
                if passed:
                    passed_count += 1
            except Exception as e:
                logger.error(f"[{iid}] worker exception: {e}")
            completed += 1
            if completed % 10 == 0:
                logger.info(f"Progress: {completed}/{len(pending)}, passed={passed_count}")

    logger.info(f"Done: {completed}/{len(pending)}, passed={passed_count}")

    # Write summary
    summary = {
        "total_failed_instances": len(failed_ids),
        "pending": len(pending),
        "completed": completed,
        "passed_with_skill": passed_count,
        "max_tries": args.max_tries,
        "model": args.llm_model,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
