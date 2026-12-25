#!/usr/bin/env python3
# Pre-load jiter native module to avoid multi-thread import race
try:
    import jiter.jiter  # noqa: F401
except ImportError:
    pass
"""SWE-bench Verified OpenHands evaluation runner (single-machine concurrent).

Runs OpenHands (CodeActAgent) on SWE-bench Verified instances (500 total).
No pool mode — uses ThreadPoolExecutor for local concurrency.

Usage:
    # Run all 500 instances with max 10 concurrent:
    python3 run_oh_eval.py --max-workers 10

    # Run a single instance:
    python3 run_oh_eval.py --single-instance django__django-11099

    # Sample 50 instances:
    python3 run_oh_eval.py --sample-n 50 --seed 42 --max-workers 10

    # Custom API:
    python3 run_oh_eval.py --llm-base-url http://localhost:8000/v1 --llm-model openai/my-model
"""
import asyncio
import json
import shlex
import os
import sys
import argparse
import logging
import subprocess
import tempfile
import time
import random
import concurrent.futures
from threading import Semaphore, Thread, Event
from queue import Queue
from typing import Any
from copy import deepcopy

import pandas as pd

# Pool mode (multi-pod coordination via NFS flock)
_task_pool = None
def _init_task_pool():
    global _task_pool
    if _task_pool is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import task_pool as _tp
        _task_pool = _tp
    return _task_pool

# ---------------------------------------------------------------------------
# OpenHands imports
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
# Constants
# ---------------------------------------------------------------------------
MAX_INFRA_RETRIES = 3

logger = logging.getLogger("OHEval")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(h)

DEFAULT_OUTPUT_DIR = "./eval_runs"
DEFAULT_PARQUET = "./data/swebench_verified.parquet"


AGENT_CLS_TO_FAKE_USER_RESPONSE_FN = {
    'CodeActAgent': codeact_user_response,
}

# Docker image prefix for SWE-bench Verified official images
# Format: swebench/sweb.eval.x86_64.{repo}_1776_{name}:latest (lowercased)
# Already encoded in parquet as image_name column
DEFAULT_DOCKER_IMAGE_PREFIX = os.environ.get(
    'EVAL_DOCKER_IMAGE_PREFIX', 'swebench/'
)

# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------
DEFAULT_LLM_BASE_URL = os.environ.get('LLM_BASE_URL', 'http://127.0.0.1:19878/v1')
DEFAULT_LLM_MODEL = os.environ.get('LLM_MODEL', 'openai/Kimi-K2.6')
DEFAULT_LLM_API_KEY = os.environ.get('LLM_API_KEY', 'sk-no-key-required')


def verify_litellm_health(base_url: str):
    import urllib.request
    health_url = base_url.rstrip('/').replace('/v1', '') + '/health'
    try:
        resp = urllib.request.urlopen(health_url, timeout=240)
        if resp.status == 200:
            logger.info(f"LiteLLM healthy: {health_url}")
        else:
            raise SystemExit(f"LiteLLM unhealthy: {health_url}")
    except Exception as e:
        raise SystemExit(f"LiteLLM not reachable: {health_url}: {e}")


# ===========================================================================
# OpenHands config / runtime helpers
# ===========================================================================

def _get_workspace_dir_name(instance_data: dict) -> str:
    """SWE-bench Verified workspace naming: {repo}__{version} with / -> __"""
    repo = instance_data.get('repo', '')
    version = instance_data.get('version', '')
    if version:
        name = f"{repo}__{version}".replace('/', '__')
    elif '/' in repo:
        name = repo.replace('/', '__')
    else:
        name = repo
    return name


def build_llm_config(
    base_url: str = DEFAULT_LLM_BASE_URL,
    model: str = DEFAULT_LLM_MODEL,
    api_key: str = DEFAULT_LLM_API_KEY,
) -> LLMConfig:
    return LLMConfig(
        model=model,
        api_key=api_key,
        base_url=base_url,
        num_retries=100,
        log_completions=True,
        modify_params=False,
        temperature=1.0,
        top_p=1.0,
        max_input_tokens=1_000_000,
        max_output_tokens=32768,
        extra_body={"chat_template_kwargs": {"thinking": True, "preserve_thinking": True}},
        native_tool_calling=True,
    )

def build_task_instruction(instance_data: dict) -> str:
    workspace_dir_name = _get_workspace_dir_name(instance_data)
    problem_statement = instance_data.get("problem_statement", "")
    base_commit = instance_data.get("base_commit", "")
    return (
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
        f"Be thorough in your exploration, testing, and reasoning. "
        f"It's fine if your thinking process is lengthy - quality and completeness are more important than brevity."
    )



def get_oh_config(
    instance_data: dict,
    llm_config: LLMConfig,
    output_dir: str,
    max_iterations: int = 300,
) -> OpenHandsConfig:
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


def initialize_oh_runtime(runtime: Runtime, instance_data: dict):
    """Initialize the runtime: copy testbed to workspace, activate conda, reset git."""
    instance_id = instance_data.get('instance_id', 'unknown')
    workspace_dir_name = _get_workspace_dir_name(instance_data)

    # Configure git and env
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

    # Source bashrc
    action = CmdRunAction(command='source ~/.bashrc')
    action.set_hard_timeout(600)
    runtime.run_action(action)

    # Work directly in /testbed (conda editable install points here)
    action = CmdRunAction(command='cd /testbed')
    action.set_hard_timeout(60)
    obs = runtime.run_action(action)
    assert_and_raise(obs.exit_code == 0, f'Failed to cd to /testbed: {str(obs)}')

    # Activate conda testbed environment
    action = CmdRunAction(
        command=(
            'if [ -d /opt/miniconda3 ]; then '
            '  . /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; '
            'fi'
        )
    )
    action.set_hard_timeout(600)
    runtime.run_action(action)

    # cd to workspace and reset git
    action = CmdRunAction(command='cd /testbed && git reset --hard')
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    assert_and_raise(obs.exit_code == 0, f'Failed to git reset: {str(obs)}')

    # === 防答案泄漏: 抹掉 base_commit 之后的未来 commit ===
    # multilingual 镜像的 base_commit 是仓库历史中间点, clone 时 master/tags 仍指向最新(含 gold fix
    # 的未来 commit), agent 能用 `git log`/`git show <hash>` 看到答案 -> 分数虚高。
    # 这里 detach 到 base, 删掉所有 ref(含 packed-refs 的 master/tags) + 清 reflog + gc prune,
    # 使未来 commit 不可达。base 及之前的正常历史保留(diff/blame 仍可用)。
    # 只删"指向 base 之后未来 commit"的 ref(master/远程/未来tag), 保留"base祖先"的 tag。
    # 这样 git log/branch 列不出未来 commit(防泄漏), 同时 setuptools_scm 仍能从过去 tag 算出
    # 正确版本(否则 pytest 等会退化成 0.1.dev 触发 minversion 拒绝运行 -> 误判 fail)。
    leak_clean = (
        'cd /testbed && BASE=$(git rev-parse HEAD) && '
        'git checkout -q --detach "$BASE" && '
        '(for r in $(git remote); do git remote remove "$r"; done) 2>/dev/null; '
        'git for-each-ref --format="%(objectname) %(refname)" | while read obj ref; do '
        'if ! git merge-base --is-ancestor "$obj" "$BASE" 2>/dev/null; then git update-ref -d "$ref" 2>/dev/null; fi; '
        'done; '
        'git reflog expire --expire=now --all 2>/dev/null; '
        'echo LEAK_CLEAN_DONE'
    )
    action = CmdRunAction(command=leak_clean)
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    if 'LEAK_CLEAN_DONE' not in (obs.content if hasattr(obs, 'content') else str(obs)):
        logger.warning(f"[leak-clean] may have failed: {str(obs)[:200]}")

    # Remove all git remotes
    action = CmdRunAction(
        command='for remote_name in $(git remote); do git remote remove "${remote_name}"; done'
    )
    action.set_hard_timeout(600)
    runtime.run_action(action)

    # Save commit id for later test patch application
    action = CmdRunAction(command='git rev-parse HEAD > /tmp/commit_id.txt')
    action.set_hard_timeout(60)
    runtime.run_action(action)

    # Java/maven: the official multilingual images run `mvn install -DskipTests`, so surefire
    # test plugins are NOT cached in .m2; at test time maven hits maven-central and gets rate
    # limited (429). Write a domestic aliyun mirror into ~/.m2/settings.xml so the agent's mvn
    # calls resolve deps offline-ish. (Grading's mvnd run restores the toolchain PATH inline
    # from /proc/1/environ in _run_tests_multilingual; the agent uses system mvn which is on the
    # default PATH, so only the mirror is needed here.)
    try:
        sys.path.append(os.environ.get("FAILFORGE_DEPS_DIR", "./deps"))
        import base64
        from swebench.harness.constants import MAP_REPO_TO_EXT as _EXT_INIT
        if _EXT_INIT.get(instance_data.get("repo", "")) == "java":
            _settings_xml = (
                "<settings><mirrors><mirror>"
                "<id>aliyun</id><name>aliyun maven</name>"
                "<url>https://maven.aliyun.com/repository/public</url>"
                "<mirrorOf>*</mirrorOf>"
                "</mirror></mirrors></settings>"
            )
            _s_b64 = base64.b64encode(_settings_xml.encode()).decode()
            action = CmdRunAction(
                command=f"mkdir -p ~/.m2 && echo '{_s_b64}' | base64 -d > ~/.m2/settings.xml"
            )
            action.set_hard_timeout(60)
            runtime.run_action(action)
            logger.info(f"[{instance_id}] wrote aliyun maven mirror to ~/.m2/settings.xml")
    except Exception as e:
        logger.warning(f"[{instance_id}] failed multilingual env setup: {e}")

    # Export PAGER=cat
    action = CmdRunAction(command='export PAGER=cat')
    action.set_hard_timeout(60)
    runtime.run_action(action)

    # Verify python is from testbed
    action = CmdRunAction(command='which python')
    action.set_hard_timeout(60)
    obs = runtime.run_action(action)
    if isinstance(obs, CmdOutputObservation) and 'testbed' not in obs.content:
        logger.warning(f"[{instance_id}] python not from testbed env: {obs.content.strip()}")


def extract_git_patch(runtime: Runtime, instance_data: dict) -> str:
    """Extract git diff from sandbox after agent finishes."""
    workspace_dir_name = _get_workspace_dir_name(instance_data)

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

    # Remove nested .git dirs
    action = CmdRunAction(command='find . -type d -name .git -not -path "./.git"')
    action.set_hard_timeout(600)
    obs = runtime.run_action(action)
    if isinstance(obs, CmdOutputObservation) and obs.exit_code == 0:
        for git_dir in [p for p in obs.content.strip().split('\n') if p]:
            runtime.run_action(CmdRunAction(command=f'rm -rf "{git_dir}"'))

    action = CmdRunAction(command='git add -A')
    action.set_hard_timeout(600)
    runtime.run_action(action)

    # Exclude files from SWE-bench docker image that are not part of the repo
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


# ===========================================================================
# Test evaluation
# ===========================================================================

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


def _run_tests_multilingual(runtime, instance_data, save_dir, ext):
    """Grade a non-Python (Go/Rust/Java/JS/PHP/Ruby/C/C++) instance.

    Uses swebench's make_test_spec().eval_script, which self-contains: reset test
    files to base, apply the test patch, build, and run the language-correct
    test command (no conda/pytest assumptions). The agent's fix already lives in
    /testbed. Parsing uses the per-repo swebench log parser; F2P/P2P match the
    parsed status_map by exact test name (no pytest `::` node-id extraction)."""
    import base64
    sys.path.append(os.environ.get("FAILFORGE_DEPS_DIR", "./deps"))
    from swebench.harness.constants import TestStatus
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.test_spec import make_test_spec

    result_file = os.path.join(save_dir, "result.txt")
    test_output_file = os.path.join(save_dir, "test_output.txt")
    grading_file = os.path.join(save_dir, "grading.json")
    os.makedirs(save_dir, exist_ok=True)

    repo = instance_data.get("repo", "")
    version = str(instance_data.get("version", ""))
    pre_patch = instance_data.get("pre_patch", "")
    f2p = list(instance_data.get("FAIL_TO_PASS", []))
    p2p = list(instance_data.get("PASS_TO_PASS", []))

    log_parser = MAP_REPO_TO_PARSER.get(repo)
    if not log_parser:
        logger.error(f"No multilingual log parser for repo={repo}")
        with open(result_file, 'w') as fp:
            fp.write('1')
        return 1

    inst = {
        "instance_id": instance_data.get("instance_id", ""),
        "repo": repo,
        "version": version,
        "base_commit": instance_data.get("base_commit", ""),
        "problem_statement": instance_data.get("problem_statement", ""),
        "hints_text": "",
        "test_patch": pre_patch,
        "FAIL_TO_PASS": f2p,
        "PASS_TO_PASS": p2p,
    }
    try:
        eval_script = make_test_spec(inst).eval_script
    except Exception as e:
        logger.error(f"make_test_spec failed for {repo} {version}: {e}")
        with open(result_file, 'w') as fp:
            fp.write('1')
        return 1

    logger.info(f"Multilingual grading repo={repo} version={version} lang={ext}")
    # The official images put the toolchain PATH (mvnd, java, cargo, node, ...) only in the
    # Docker ENV. swebench's own harness runs eval via `docker exec`, which auto-injects that
    # ENV. OpenHands instead runs commands in a tmux pane under `su root -` (a login shell that
    # resets PATH to /etc/environment's default), losing the toolchain. Restore the full Docker
    # ENV from PID 1 (the container entrypoint still holds it) before running eval.sh. Generic
    # across languages, no hardcoded paths.
    restore_env = (
        'set -a; while IFS= read -r -d "" _kv; do export "$_kv"; done < /proc/1/environ; set +a; '
    )
    # B-fix: grading 用 docker exec 在同一容器开新进程跑 eval.sh, 绕开 OpenHands tmux/bash session
    # (该 session 在 agent finish 后残留脏 PS1, 导致 run_action 发 eval.sh 被误判完成秒回空)。
    # exec_run 是全新 shell, 不重启容器、不动文件系统, 默认继承容器 ENV(工具链 PATH 齐全)。
    # 环境恢复修复: 镜像 pre_install(lucene/rxjava 改 gradle testLogging 输出逐方法; lombok 注入 ant test.instance
    # target)在镜像构建期生效, 但 agent 解题时 git checkout . 会把这些 build 配置还原成 base, 导致 grading 时
    # gradle 只输出 task级(SUCCESS)无逐方法 / ant target 缺失 -> parser sm=0 误判失败。这里在 eval.sh 前重新应用
    # pre_install(+build)。gradle 的 sed 幂等; lombok 先 git checkout 配置文件保证只注入一次。
    _pre_prefix = ""
    try:
        from swebench.harness.constants.java import MAP_REPO_VERSION_TO_SPECS_JAVA as _SPJ
        _sp = _SPJ.get(repo, {}).get(version, {})
        _pre_cmds = list(_sp.get("pre_install", []) or [])
        if _pre_cmds:
            _restore = ""
            if repo == "projectlombok/lombok":
                _restore = "git checkout -- buildScripts/tests.ant.xml 2>/dev/null || true\n"
            _build_cmds = list(_sp.get("build", []) or [])
            _pre_prefix = "cd /testbed\n" + _restore + "\n".join(_pre_cmds) + "\n" + "\n".join(_build_cmds) + "\n"
            logger.info("[ml-grade] re-apply pre_install for %s (%d pre, %d build)" % (repo, len(_pre_cmds), len(_build_cmds)))
    except Exception as _pe:
        logger.warning("[ml-grade] pre_install prep failed for %s: %s" % (repo, _pe))
    script_b64 = base64.b64encode(eval_script.encode()).decode()
    _full = ("echo %s | base64 -d > /tmp/eval.sh && cd /testbed && " % script_b64) + _pre_prefix + "bash /tmp/eval.sh"
    import time as _t; _t0=_t.time()
    test_output = ""
    try:
        _container = getattr(runtime, "container", None)
        if _container is None:
            raise RuntimeError("runtime.container unavailable")
        _ec, _out = _container.exec_run(["/bin/bash", "-c", _full], demux=False, workdir="/testbed")
        test_output = _out.decode("utf-8", errors="replace") if isinstance(_out, (bytes, bytearray)) else str(_out)
        logger.info("[ml-grade-diag] exec_run took %.1fs exit=%s clen=%d" % (_t.time()-_t0, _ec, len(test_output)))
    except Exception as _ee:
        # fallback: 回到 run_action 路径(可能秒回空, 但保证不崩)
        logger.warning("[ml-grade] exec_run failed (%s), fallback to run_action" % _ee)
        action = CmdRunAction(
            command=f"echo '{script_b64}' | base64 -d > /tmp/eval.sh && {restore_env}cd /testbed && bash /tmp/eval.sh"
        )
        action.set_hard_timeout(600)
        obs = runtime.run_action(action)
        test_output = obs.content if hasattr(obs, "content") else str(obs)
        logger.info("[ml-grade-diag] fallback run_action clen=%d" % len(test_output or ""))
    with open(test_output_file, "w", encoding="utf-8") as fp:
        fp.write(test_output)

    class MinimalTestSpec:
        def __init__(self, repo, version, instance_id):
            self.repo = repo
            self.version = version
            self.instance_id = instance_id

    test_spec = MinimalTestSpec(repo, version, inst["instance_id"])
    status_map = log_parser(test_output, test_spec)

    f2p_success, f2p_failure = [], []
    for tc in f2p:
        nid = tc.strip()
        if status_map.get(nid) == TestStatus.PASSED.value:
            f2p_success.append(tc)
        else:
            f2p_failure.append(tc)

    p2p_success, p2p_failure = [], []
    for tc in p2p:
        nid = tc.strip()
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
        "status_map_size": len(status_map),
        "test_exit_code": -1,
        "grading_mode": "testspec_multilingual",
        "language": ext,
    }
    with open(grading_file, 'w', encoding='utf-8') as fp:
        json.dump(grading_result, fp, ensure_ascii=False, indent=2)
    with open(result_file, 'w', encoding='utf-8') as fp:
        fp.write('0' if resolved else '1')
    logger.info(f"Grading[ml]: resolved={resolved}, f2p={len(f2p_success)}/{len(f2p)}, "
                f"p2p_fail={len(p2p_failure)}/{len(p2p)}, status_map={len(status_map)}")
    return 0 if resolved else 1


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

    # === Language dispatch: non-Python repos use swebench multilingual eval_script ===
    try:
        from swebench.harness.constants import MAP_REPO_TO_EXT as _SWEB_EXT
        _ext = _SWEB_EXT.get(repo)
    except Exception:
        _ext = None
    if _ext is not None and _ext != "py":
        return _run_tests_multilingual(runtime, instance_data, save_dir, _ext)

    spec = MAP_REPO_VERSION_TO_SPECS.get(repo.lower(), {}).get(version, {})
    test_cmd_prefix = spec.get("test_cmd", "")
    use_exec_cmd_grading = not test_cmd_prefix

    if use_exec_cmd_grading:
        logger.info(f"No TestSpec for repo={repo} version={version}, using exec-cmd grading (SWE-gym mode)")
    else:
        logger.info(f"Using TestSpec grading for repo={repo} version={version}")

    pre_patch = instance_data.get("pre_patch", "")

    if not use_exec_cmd_grading:
        # Use swegym's make_test_command if available (handles all repo-specific quirks)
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
            # Fallback: manual directives construction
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
            # F2P/P2P entries may be full commands (source...&&pytest <node>) or bare node ids.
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
    instance_id: str, instance_data: dict, llm_config: LLMConfig,
    try_time: int, save_dir: str, max_iterations: int = 300,
) -> int:
    """Run one OpenHands attempt. Returns 0 if tests pass, 1 if fail, -99 for infra retry."""
    result_file = os.path.join(save_dir, 'result.txt')
    if os.path.exists(result_file):
        try:
            with open(result_file) as f:
                return int(f.read().strip())
        except Exception:
            pass

    # Check if we can skip agent and only re-grade
    traj_file = os.path.join(save_dir, 'trajectory.json')
    patch_file = os.path.join(save_dir, 'fix.patch')
    grading_file = os.path.join(save_dir, 'grading.json')
    regrade_only = (
        os.path.isdir(save_dir)
        and os.path.exists(traj_file)
        and os.path.exists(patch_file)
        and not os.path.exists(grading_file)
    )

    if regrade_only:
        logger.info(f"[{instance_id}] regrade-only: trajectory+patch exist, skipping agent")
        config = get_oh_config(instance_data, llm_config, save_dir, max_iterations)
        runtime = None
        try:
            runtime = create_runtime(config)
            call_async_from_sync(runtime.connect)
            initialize_oh_runtime(runtime, instance_data)

            # Apply the existing fix.patch
            import base64
            with open(patch_file) as pf:
                git_patch = pf.read()
            if git_patch.strip():
                from openhands.events.action import CmdRunAction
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
                apply_out = obs.content[:300] if hasattr(obs, 'content') else str(obs)[:300]

                # Verify: check if git diff shows changes
                action = CmdRunAction(command='cd /testbed && git diff --stat')
                action.set_hard_timeout(60)
                diff_obs = runtime.run_action(action)
                diff_out = diff_obs.content.strip() if hasattr(diff_obs, 'content') else ''

                if apply_ec != 0:
                    logger.warning(f"[{instance_id}] regrade: git apply FAILED (ec={apply_ec}): {apply_out}")
                if not diff_out:
                    logger.warning(f"[{instance_id}] regrade: git diff empty after apply! patch may not have applied")
                else:
                    logger.info(f"[{instance_id}] regrade: applied fix.patch ({len(git_patch)} bytes), diff: {diff_out[:200]}")

            test_status = run_tests_in_runtime(runtime, instance_data, save_dir)
            if test_status == 0:
                return 0
            # Check if grading.json exists (eval completed normally)
            grading_path = os.path.join(save_dir, 'grading.json')
            if os.path.exists(grading_path):
                # Eval completed but not resolved -> keep this try, move to next try
                logger.info(f"[{instance_id}] regrade: grading complete but not resolved, moving to next try")
                return 1
            else:
                # grading.json missing (infra failure) -> delete try dir, retry this try
                logger.info(f"[{instance_id}] regrade: no grading.json (infra failure), deleting try for retry")
                import shutil
                shutil.rmtree(save_dir, ignore_errors=True)
                return -99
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

    if os.path.isdir(save_dir):
        import shutil
        logger.info(f"[{instance_id}] cleaning incomplete try_{try_time}")
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    config = get_oh_config(instance_data, llm_config, save_dir, max_iterations)
    os.makedirs(save_dir, exist_ok=True)
    config.save_trajectory_path = os.path.join(save_dir, "oh_trajectory.json")

    runtime = None
    try:
        runtime = create_runtime(config)
        call_async_from_sync(runtime.connect)

        initialize_oh_runtime(runtime, instance_data)

        task_desc = build_task_instruction(instance_data)
        message_action = MessageAction(content=task_desc)

        state: State | None = asyncio.run(
            run_controller(
                config=config,
                initial_user_action=message_action,
                runtime=runtime,
                fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN.get(
                    'CodeActAgent'
                ),
            )
        )

        if state and is_fatal_evaluation_error(state.last_error):
            logger.error(f"[{instance_id}] Fatal error: {state.last_error}")
            return -99

        # Extract git patch
        git_patch = extract_git_patch(runtime, instance_data)
        patch_file = os.path.join(save_dir, 'fix.patch')
        with open(patch_file, 'w') as f:
            f.write(git_patch)
        logger.info(f"[{instance_id}] patch saved ({len(git_patch)} bytes)")

        # Save trajectory
        if state:
            histories = [event_to_dict(event) for event in state.history]
            traj_file = os.path.join(save_dir, 'trajectory.json')
            with open(traj_file, 'w') as f:
                json.dump(histories, f, ensure_ascii=False, default=str)
            metrics = get_metrics(state)
            metrics_file = os.path.join(save_dir, 'metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, ensure_ascii=False, default=str)

        # Run tests inside the same runtime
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


# ===========================================================================
# Retry wrapper
# ===========================================================================

def run_eval_instance(instance_id, instance_data, llm_config, output_dir, max_tries=1, max_iterations=300):
    """Run eval on one instance with up to max_tries. Returns (instance_id, passed)."""
    inst_root = os.path.join(output_dir, instance_id)
    os.makedirs(inst_root, exist_ok=True)

    start_try = 0
    for t in range(max_tries):
        try_dir = os.path.join(inst_root, f"try_{t}")
        grading_file = os.path.join(try_dir, "grading.json")
        result_file = os.path.join(try_dir, "result.txt")
        if os.path.isdir(try_dir):
            if os.path.exists(grading_file):
                # Grading exists -> this try is complete (pass or fail), skip to next
                try:
                    with open(result_file) as rf:
                        if int(rf.read().strip()) == 0:
                            logger.info(f"[{instance_id}] try_{t} already passed")
                            return (instance_id, True)
                except Exception:
                    pass
                logger.info(f"[{instance_id}] try_{t} has grading (not resolved), skipping to next try")
                start_try = t + 1
            elif os.path.exists(os.path.join(try_dir, "trajectory.json")) and os.path.exists(os.path.join(try_dir, "fix.patch")):
                # Has trajectory+patch but no grading -> regrade
                logger.info(f"[{instance_id}] try_{t} has trajectory+patch but no grading, will regrade")
                start_try = t
                break
            else:
                # Incomplete try (no grading, missing traj/patch) -> delete and retry
                import shutil
                logger.info(f"[{instance_id}] try_{t} incomplete, cleaning for re-run")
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
                try_time, save_dir, max_iterations,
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


# ===========================================================================
# Docker image pre-pull
# ===========================================================================

def pre_pull_image(image_name: str, instance_id: str) -> bool:
    try:
        rc = subprocess.run(
            ["docker", "pull", image_name],
            capture_output=True, timeout=900,
        )
        if rc.returncode != 0:
            err = rc.stderr[:200].decode(errors='replace')
            logger.error(f"[{instance_id}] docker pull failed: {err}")
            return False
        return True
    except Exception as e:
        logger.error(f"[{instance_id}] docker pull exception: {e}")
        return False


# ===========================================================================
# Main
# ===========================================================================

def load_parquet(path):
    df = pd.read_parquet(path)
    data = {}
    for _, row in df.iterrows():
        d = row.to_dict()
        iid = d["instance_id"]
        data[iid] = d
    return data


def main():
    parser = argparse.ArgumentParser(description="SWE-bench Verified OpenHands Evaluation")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--parquet", default=DEFAULT_PARQUET)
    parser.add_argument("--max-workers", type=int, default=10,
                        help="Concurrent instances")
    parser.add_argument("--max-pulls", type=int, default=5,
                        help="Concurrent docker pulls")
    parser.add_argument("--max-tries", type=int, default=1,
                        help="Max tries per instance (Pass@k)")
    parser.add_argument("--max-iterations", type=int, default=300,
                        help="Max agent iterations per attempt")
    parser.add_argument("--single-instance", default="",
                        help="Run one instance and exit")
    parser.add_argument("--sample-n", type=int, default=0,
                        help="Sample N instances (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-api-key", default=DEFAULT_LLM_API_KEY)
    parser.add_argument("--skip-health-check", action="store_true",
                        help="Skip litellm health check")
    parser.add_argument("--pool-mode", action="store_true",
                        help="Use NFS pool for multi-pod coordination")
    parser.add_argument("--pool-dir", default="",
                        help="Pool directory (required if --pool-mode)")
    parser.add_argument("--worker-id", default="",
                        help="Worker ID for pool mode (default: hostname)")
    parser.add_argument("--run-name", default="",
                        help="Sub-directory name under output-dir")
    args = parser.parse_args()

    if not os.path.exists(args.parquet):
        raise SystemExit(f"parquet not found: {args.parquet}")

    logger.info(f"Loading parquet: {args.parquet}")
    parquet_data = load_parquet(args.parquet)
    logger.info(f"Loaded {len(parquet_data)} instances")

    llm_config = build_llm_config(args.llm_base_url, args.llm_model, args.llm_api_key)

    if not args.skip_health_check:
        verify_litellm_health(args.llm_base_url)

    output_dir = args.output_dir
    if args.run_name:
        output_dir = os.path.join(output_dir, args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    # ===== single-instance mode =====
    if args.single_instance:
        iid = args.single_instance
        if iid not in parquet_data:
            raise SystemExit(f"instance {iid} not in parquet")
        idata = parquet_data[iid]
        image_name = idata.get("image_name", "")
        if image_name:
            logger.info(f"Pre-pulling {image_name}...")
            pre_pull_image(image_name, iid)
        logger.info(f"Running {iid}")
        _, passed = run_eval_instance(
            iid, idata, llm_config, output_dir,
            max_tries=args.max_tries, max_iterations=args.max_iterations,
        )
        logger.info(f"Result: {'PASS' if passed else 'FAIL'}")
        return

    # ===== pool mode (multi-pod) =====
    if args.pool_mode:
        tp = _init_task_pool()
        pool_dir = args.pool_dir
        if not pool_dir:
            # Auto-derive from output_dir
            pool_dir = output_dir.replace("oh_eval_runs", "oh_eval_pool")
            os.makedirs(pool_dir, exist_ok=True)
            logger.info(f"[pool] auto pool_dir: {pool_dir}")
        tp.init_pool_paths(pool_dir)
        worker_id = args.worker_id or f"host_{os.uname().nodename}"
        dataset_filter = os.path.splitext(os.path.basename(args.parquet))[0]

        # Auto-seed pool if empty
        pool_file = os.path.join(pool_dir, "pool.jsonl")
        pool_file_exists = os.path.isfile(pool_file) and os.path.getsize(pool_file) > 0
        summary = tp.pool_summary()
        total_tasks = sum(summary.values())
        if not pool_file_exists:
            logger.info(f"[pool] pool.jsonl missing or empty, auto-seeding...")
            all_ids = sorted(parquet_data.keys())
            if args.sample_n > 0 and args.sample_n < len(all_ids):
                rng = random.Random(args.seed)
                seed_ids = sorted(rng.sample(all_ids, args.sample_n))
            else:
                seed_ids = all_ids

            # Check existing results to mark as done
            new_rows = []
            skip_done = 0
            for iid in seed_ids:
                inst_root = os.path.join(output_dir, iid)
                has_result = False
                for t in range(args.max_tries):
                    rf = os.path.join(inst_root, f"try_{t}", "result.txt")
                    if os.path.exists(rf):
                        has_result = True
                        break
                if has_result:
                    new_rows.append({"dataset": dataset_filter, "instance": iid, "status_override": "done"})
                    skip_done += 1
                else:
                    new_rows.append({"dataset": dataset_filter, "instance": iid})

            # Write to pool via task_pool.add_tasks (pending only, done ones handled separately)
            pending_rows = [r for r in new_rows if "status_override" not in r]
            added = tp.add_tasks(pending_rows, dedup=True)
            logger.info(f"[pool] seeded: {added} pending, {skip_done} already done, {len(seed_ids)} total")

        logger.info(f"[pool] worker={worker_id} pool_dir={pool_dir} dataset={dataset_filter} "
                     f"workers={args.max_workers} pulls={args.max_pulls}")
        summary = tp.pool_summary()
        logger.info(f"[pool] status: {summary}")

        pull_sem = Semaphore(args.max_pulls)
        ready_queue = Queue()
        pool_drained = Event()

        MAX_PULL_RETRIES = 3

        def puller():
            empty_streak = 0
            while True:
                while ready_queue.qsize() >= 2 * args.max_workers:
                    time.sleep(10)
                try:
                    row = tp.claim_one(worker_id, dataset=dataset_filter)
                except Exception as e:
                    logger.warning(f"[pool] claim_one error: {e}")
                    time.sleep(5)
                    continue
                if row is None:
                    empty_streak += 1
                    if empty_streak >= 5:
                        logger.info(f"[pool] drained after 5 empty claims")
                        break
                    time.sleep(30)
                    continue
                empty_streak = 0
                iid = row["instance"]
                idata = parquet_data.get(iid)
                if idata is None:
                    logger.warning(f"[pool] {iid}: not in parquet, skipping")
                    tp.mark_done_one(iid, 0, worker_id)
                    continue
                image_name = idata.get("image_name", "")
                if not image_name:
                    logger.warning(f"[pool] {iid}: no image_name, skipping")
                    tp.mark_done_one(iid, 1, worker_id)
                    continue

                pulled = False
                with pull_sem:
                    for attempt in range(MAX_PULL_RETRIES):
                        rc = subprocess.run(
                            ["docker", "pull", image_name],
                            capture_output=True, timeout=900,
                        )
                        if rc.returncode == 0:
                            pulled = True
                            break
                        err = rc.stderr[:200].decode(errors='replace').replace(chr(10), ' ')
                        logger.warning(f"[pool] {iid}: docker pull attempt {attempt+1}/{MAX_PULL_RETRIES}: {err}")
                        time.sleep(5)

                if not pulled:
                    logger.error(f"[pool] {iid}: docker pull failed after {MAX_PULL_RETRIES} attempts")
                    tp.mark_done_one(iid, 1, worker_id)
                    continue
                ready_queue.put((iid, idata))
            pool_drained.set()

        pull_thread = Thread(target=puller, daemon=True)
        pull_thread.start()

        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            active = {}
            while True:
                while len(active) < args.max_workers:
                    try:
                        iid, idata = ready_queue.get(timeout=1)
                    except Exception:
                        if pool_drained.is_set() and ready_queue.empty():
                            break
                        continue
                    fut = executor.submit(
                        run_eval_instance, iid, idata, llm_config, output_dir,
                        max_tries=args.max_tries, max_iterations=args.max_iterations,
                    )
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

    # ===== batch mode =====
    all_ids = sorted(parquet_data.keys())
    if args.sample_n > 0 and args.sample_n < len(all_ids):
        rng = random.Random(args.seed)
        selected_ids = sorted(rng.sample(all_ids, args.sample_n))
        logger.info(f"Sampled {len(selected_ids)} / {len(all_ids)} (seed={args.seed})")
    else:
        selected_ids = all_ids
        logger.info(f"Running all {len(selected_ids)} instances")

    # Skip already-passed instances
    pending = []
    already_passed = 0
    for iid in selected_ids:
        inst_root = os.path.join(output_dir, iid)
        passed_any = False
        for t in range(args.max_tries):
            rf = os.path.join(inst_root, f"try_{t}", "result.txt")
            if os.path.exists(rf):
                try:
                    with open(rf) as f:
                        if int(f.read().strip()) == 0:
                            passed_any = True
                            break
                except Exception:
                    pass
        if passed_any:
            already_passed += 1
        else:
            pending.append(iid)

    logger.info(f"Already passed: {already_passed}, Pending: {len(pending)}")

    if not pending:
        logger.info("Nothing to do.")
        return

    # Run with concurrent execution
    pull_sem = Semaphore(args.max_pulls)
    completed = 0
    passed_count = already_passed
    failed_count = 0

    def _worker(iid):
        idata = parquet_data[iid]
        image_name = idata.get("image_name", "")
        if image_name:
            with pull_sem:
                if not pre_pull_image(image_name, iid):
                    return (iid, False)
        return run_eval_instance(
            iid, idata, llm_config, output_dir,
            max_tries=args.max_tries, max_iterations=args.max_iterations,
        )

    logger.info(f"Starting evaluation: {len(pending)} instances, {args.max_workers} workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(_worker, iid): iid for iid in pending}
        for fut in concurrent.futures.as_completed(futures):
            iid = futures[fut]
            try:
                _, passed = fut.result(timeout=28800)  # 8h timeout per instance
                if passed:
                    passed_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                logger.error(f"[{iid}] worker exception: {e}")
                failed_count += 1
            completed += 1
            if completed % 10 == 0:
                total = already_passed + len(pending)
                logger.info(
                    f"Progress: {completed}/{len(pending)} done, "
                    f"pass={passed_count}/{total} ({100*passed_count/total:.1f}%)"
                )

    total = already_passed + len(pending)
    logger.info(f"Evaluation complete: pass={passed_count}/{total} ({100*passed_count/total:.1f}%)")

    # Write summary
    summary = {
        "total_instances": total,
        "passed": passed_count,
        "failed": failed_count,
        "already_passed": already_passed,
        "pass_rate": round(passed_count / total * 100, 2) if total > 0 else 0,
        "max_tries": args.max_tries,
        "model": args.llm_model,
        "base_url": args.llm_base_url,
    }
    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Summary written to {summary_file}")


if __name__ == "__main__":
    main()
