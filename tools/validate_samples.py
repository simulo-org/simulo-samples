#!/usr/bin/env python3
"""Check the sample catalog and repository structure without cloud access."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "samples"
ASSETS_DIR = ROOT / "assets"
CATALOG_PATH = ROOT / "samples.toml"
README_PATH = ROOT / "README.md"
INDEX_BEGIN = "<!-- BEGIN INDEX -->"
INDEX_END = "<!-- END INDEX -->"
README_HEADINGS = [
    "What this shows",
    "Prerequisites",
    "Assets",
    "Files and APIs",
    "Run it",
    "What to expect",
    "Inspecting results",
    "Troubleshooting",
    "Extending it",
    "Assets, licensing, attribution",
]
REQUIRED_FIELDS = {
    "slug": str,
    "title": str,
    "robot": str,
    "task": str,
    "concepts": list,
    "assets": list,
    "jobs": list,
    "gpu": bool,
    "difficulty": str,
    "learning_goal": str,
    "runtime_minutes": int,
    "published": bool,
}
DIFFICULTIES = ("introductory", "intermediate", "advanced")
# Each sample submits exactly one training job, from train.py. Its other entry points
# keep the lifecycle visible without changing the catalog's one-job meaning.
ENTRY_FILE = "train.py"
PREVIEW_FILE = "preview.py"
EVAL_FILE = "eval.py"
# The requirements file that `simulo run` sends with the evaluation beside it.
REQUIREMENTS_FILE = "eval.md"
PLAY_FILE = "play.py"
SAMPLE_FILES = {
    ".simuloignore",
    "README.md",
    "task.py",
    PREVIEW_FILE,
    ENTRY_FILE,
    EVAL_FILE,
    REQUIREMENTS_FILE,
    PLAY_FILE,
}
# A sample may add modules beside those. `anomaly.py` is a second training job that shows the
# anomaly guard catching a reward mistake; the catalog row still lists only the job of
# train.py. `track.py` is a helper module that task.py imports.
ANOMALY_FILE = "anomaly.py"
OPTIONAL_SAMPLE_FILES = {ANOMALY_FILE, "track.py"}
IGNORED_SAMPLE_ENTRIES = {"__pycache__", ".simulo"}
SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
# The kinds `simulo asset publish --kind` accepts. A catalog reference is
# `[<publisher>/]<kind>/<name>:v<N>`, so a directory at `assets/<kind>/<name>/`
# maps onto the reference a sample declares without any further bookkeeping.
ASSET_KINDS = ("robot", "world", "prop")
# Every kind a catalog reference may name. Demonstrations and models come from a publisher's
# catalog, such as `simulo/model/smolvla:v1`; this repository ships no files for them.
CATALOG_KINDS = (*ASSET_KINDS, "demonstrations", "model")
# The file formats the platform starts an asset package from. Each asset
# directory keeps exactly one of these at its own root, beside the meshes and
# other files it references, so `--entry <file>` is always a bare filename.
ASSET_ENTRY_SUFFIXES = (".urdf", ".usd", ".usda", ".usdc", ".usdz")
# The platform assigns asset versions as v1, v2, and so on.
ASSET_VERSION_PATTERN = re.compile(r"v[1-9][0-9]*\Z")
ASSETS_README = "README.md"


class ValidationError(Exception):
    """A catalog or repository structure violation."""


def fail(message: str) -> None:
    raise ValidationError(message)


def require_exact_type(value: Any, expected: type, label: str) -> None:
    if type(value) is not expected:
        fail(f"{label} must be a {expected.__name__}")


def load_catalog() -> list[dict[str, Any]]:
    try:
        catalog = tomllib.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        fail(f"samples.toml is invalid TOML: {error}")

    entries = catalog.get("samples", [])
    if not isinstance(entries, list):
        fail("samples must be an array of tables")
    return entries


def validate_entry(entry: Any, index: int) -> dict[str, Any]:
    if not isinstance(entry, dict):
        fail(f"samples[{index}] must be a table")

    for field, expected_type in REQUIRED_FIELDS.items():
        if field not in entry:
            fail(f"samples[{index}] is missing {field}")
        require_exact_type(entry[field], expected_type, f"samples[{index}].{field}")

    slug = entry["slug"]
    if not SLUG_PATTERN.fullmatch(slug):
        fail(f"samples[{index}].slug must be lowercase letters, digits, and hyphens")

    for field in ("title", "robot", "task", "learning_goal"):
        if not entry[field].strip():
            fail(f"samples[{index}].{field} must not be empty")

    for field in ("concepts", "assets", "jobs"):
        if not all(type(item) is str and item.strip() for item in entry[field]):
            fail(f"samples[{index}].{field} must contain only non-empty strings")
    if len(entry["jobs"]) != 1:
        fail(f"samples[{index}].jobs must list exactly one job, the one {ENTRY_FILE} declares")

    if entry["difficulty"] not in DIFFICULTIES:
        fail(f"samples[{index}].difficulty must be one of: {', '.join(DIFFICULTIES)}")

    # The generated index prints this for every row, so a zero or negative value
    # would render as nonsense.
    if entry["runtime_minutes"] <= 0:
        fail(f"samples[{index}].runtime_minutes must be greater than zero")

    return entry


def read_index_block(readme: str) -> str:
    begin = readme.find(INDEX_BEGIN)
    end = readme.find(INDEX_END)
    if begin == -1 or end == -1 or end < begin:
        fail("README.md must contain one ordered generated index block")
    if readme.find(INDEX_BEGIN, begin + 1) != -1 or readme.find(INDEX_END, end + 1) != -1:
        fail("README.md must contain exactly one generated index block")
    content_start = begin + len(INDEX_BEGIN)
    return readme[content_start:end]


def render_index(entries: list[dict[str, Any]]) -> str:
    visible = present_entries(entries)
    if not visible:
        return "\nNo sample directories are available in this checkout.\n"

    lines = ["", "| Sample | Difficulty | Main lesson | Assets |", "| --- | --- | --- | --- |"]
    for entry in visible:
        assets = ", ".join(f"`{asset}`" for asset in entry["assets"]) or "None"
        lines.append(
            f"| [{entry['title']}](samples/{entry['slug']}/) | "
            f"{entry['difficulty'].capitalize()} | {entry['learning_goal']} | {assets} |"
        )
    return "\n".join(lines) + "\n"


def write_index(entries: list[dict[str, Any]]) -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    block = render_index(entries)
    begin = readme.find(INDEX_BEGIN)
    end = readme.find(INDEX_END)
    if begin == -1 or end == -1 or end < begin:
        fail("README.md must contain one ordered generated index block")
    start = begin + len(INDEX_BEGIN)
    README_PATH.write_text(readme[:start] + block + readme[end:], encoding="utf-8")


def validate_directories(entries: list[dict[str, Any]]) -> None:
    slugs = [entry["slug"] for entry in entries]
    if len(slugs) != len(set(slugs)):
        fail("samples.toml contains duplicate slugs")

    directories = (
        {path.name: path for path in SAMPLES_DIR.iterdir() if path.is_dir()}
        if SAMPLES_DIR.is_dir()
        else {}
    )
    entries_by_slug = {entry["slug"]: entry for entry in entries}
    catalog_slugs = set(entries_by_slug)

    unknown_directories = sorted(set(directories) - catalog_slugs)
    published_slugs = {slug for slug, entry in entries_by_slug.items() if entry["published"]}
    missing_directories = sorted(published_slugs - set(directories))
    if unknown_directories:
        fail(f"sample directories missing from samples.toml: {', '.join(unknown_directories)}")
    if missing_directories:
        fail(f"samples.toml entries missing directories: {', '.join(missing_directories)}")

    errors: list[str] = []
    for slug, directory in sorted(directories.items()):
        # Importing a sample, which `simulo run` and therefore --discover do, leaves
        # __pycache__/ behind, and an offline `simulo run` leaves .simulo/. Both are
        # ignored by git and neither is part of the sample.
        present = {path.name for path in directory.iterdir()} - IGNORED_SAMPLE_ENTRIES
        missing = sorted(SAMPLE_FILES - present)
        unexpected = sorted(present - SAMPLE_FILES - OPTIONAL_SAMPLE_FILES)
        if missing or unexpected:
            expected = ", ".join(sorted(SAMPLE_FILES))
            if OPTIONAL_SAMPLE_FILES:
                expected += f" and optionally {', '.join(sorted(OPTIONAL_SAMPLE_FILES))}"
            actual = ", ".join(sorted(present)) or "(empty)"
            details = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if unexpected:
                details.append(f"unexpected {', '.join(unexpected)}")
            errors.append(
                f"samples/{slug}/: {'; '.join(details)}; expected {expected}; found {actual}"
            )
        for file_name in present:
            if not (directory / file_name).is_file():
                errors.append(f"samples/{slug}/{file_name} must be a regular file")
    if errors:
        fail(
            "every sample now requires task.py, preview.py, train.py, eval.py, eval.md, "
            "and play.py; replace the incomplete sample files before this check can pass:\n- "
            + "\n- ".join(errors)
        )


# simulo.evaluate() places environments this far apart when its call passes no
# env_spacing, so an evaluation that omits the keyword uses this value.
EVALUATE_DEFAULT_ENV_SPACING = 4.0


def parse_python(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as error:
        fail(f"{path.relative_to(ROOT)} is not valid Python: {error.msg} on line {error.lineno}")


def calls_named(tree: ast.Module, name: str) -> list[ast.Call]:
    """Calls to `name(...)` or `<anything>.name(...)`."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            isinstance(node.func, ast.Name)
            and node.func.id == name
            or isinstance(node.func, ast.Attribute)
            and node.func.attr == name
        )
    ]


def find_observation_calls(path: Path) -> list[int]:
    """Return lines that call get_observations() in an evaluation entry point."""
    return [call.lineno for call in calls_named(parse_python(path), "get_observations")]


def validate_evaluations(entries: list[dict[str, Any]]) -> None:
    violations = []
    for entry in present_entries(entries):
        path = SAMPLES_DIR / entry["slug"] / EVAL_FILE
        for line in find_observation_calls(path):
            violations.append(f"{path.relative_to(ROOT)}:{line}")
    if violations:
        fail(
            "evaluation must use independent task state, not get_observations(): "
            + ", ".join(violations)
        )


def module_numbers(directory: Path) -> dict[str, ast.expr]:
    """Module-level `NAME = <expression>` assignments across a sample's Python files."""
    assignments: dict[str, ast.expr] = {}
    for path in sorted(directory.glob("*.py")):
        for node in parse_python(path).body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                assignments.setdefault(node.targets[0].id, node.value)
    return assignments


def evaluate_number(
    node: ast.expr, names: dict[str, ast.expr], seen: tuple[str, ...] = ()
) -> float:
    """A number from literals, module constants, and + - * / between them."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in names and node.id not in seen:
        return evaluate_number(names[node.id], names, (*seen, node.id))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = evaluate_number(node.operand, names, seen)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = evaluate_number(node.left, names, seen)
        right = evaluate_number(node.right, names, seen)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("not a number")


def spacing_keyword(call: ast.Call, path: Path, default: float | None = None) -> float:
    """The env_spacing a call passes, or `default` when it passes none.

    The value is a number, or a module-level constant of the sample built from numbers, so
    training and evaluation can share one named spacing.
    """
    location = f"{path.relative_to(ROOT)}:{call.lineno}"
    if any(keyword.arg is None for keyword in call.keywords):
        fail(
            f"{location} passes **keyword arguments, so its env_spacing cannot be read "
            "without running it; pass env_spacing=<number>"
        )
    for keyword in call.keywords:
        if keyword.arg != "env_spacing":
            continue
        try:
            value = evaluate_number(keyword.value, module_numbers(path.parent))
        except (ValueError, ZeroDivisionError):
            value = 0.0
        if value > 0:
            return value
        fail(
            f"{location} sets env_spacing to something other than a positive number, so it "
            "cannot be compared with the other entry point; write the number itself, or a "
            "module-level constant made of numbers"
        )
    if default is None:
        fail(
            f"{location} does not pass env_spacing, so the spacing training uses cannot be "
            "read from the file; pass env_spacing=<number>"
        )
    return default


def training_env_spacing(directory: Path) -> tuple[float, Path]:
    """The spacing every LearningEnv the training job builds uses.

    train.py usually builds the environment itself. When it builds none, the sample
    shares a helper in task.py that train.py calls, so that file is read instead.
    """
    for path in (directory / ENTRY_FILE, directory / "task.py"):
        calls = calls_named(parse_python(path), "LearningEnv")
        if not calls:
            continue
        spacings = {spacing_keyword(call, path) for call in calls}
        if len(spacings) != 1:
            values = ", ".join(f"{value:g}" for value in sorted(spacings))
            fail(
                f"{path.relative_to(ROOT)} builds environments with different env_spacing "
                f"values ({values}); use one value so evaluation can match it"
            )
        return spacings.pop(), path
    fail(
        f"neither samples/{directory.name}/{ENTRY_FILE} nor samples/{directory.name}/task.py "
        "calls LearningEnv(...), so the training env_spacing cannot be found; build the "
        "training environment with an explicit env_spacing in one of them"
    )


def evaluation_env_spacing(directory: Path) -> float:
    """The spacing the one simulo.evaluate() call in eval.py uses."""
    path = directory / EVAL_FILE
    # eval.py names its own job function evaluate, so only the qualified call counts.
    calls = [
        call
        for call in calls_named(parse_python(path), "evaluate")
        if isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "simulo"
    ]
    if len(calls) != 1:
        fail(
            f"{path.relative_to(ROOT)} must call simulo.evaluate(...) exactly once so its "
            f"env_spacing can be compared with training; found {len(calls)} calls"
        )
    return spacing_keyword(calls[0], path, default=EVALUATE_DEFAULT_ENV_SPACING)


def trains_from_demonstrations(directory: Path) -> bool:
    """Whether training reads recorded frames with simulo.ILTrainer and builds no environment.

    Such a job lays out no environments, so there is no training spacing for evaluation to match.
    """
    if not calls_named(parse_python(directory / ENTRY_FILE), "ILTrainer"):
        return False
    return not any(
        calls_named(parse_python(path), "LearningEnv")
        for path in (directory / ENTRY_FILE, directory / "task.py")
    )


def validate_env_spacing(entries: list[dict[str, Any]]) -> None:
    """Evaluation must lay environments out exactly as training did."""
    mismatches = []
    for entry in present_entries(entries):
        directory = SAMPLES_DIR / entry["slug"]
        if trains_from_demonstrations(directory):
            continue
        trained, training_path = training_env_spacing(directory)
        evaluated = evaluation_env_spacing(directory)
        if trained != evaluated:
            mismatches.append(
                f"{training_path.relative_to(ROOT)} trains with env_spacing={trained:g} but "
                f"samples/{entry['slug']}/{EVAL_FILE} evaluates with env_spacing={evaluated:g}"
            )
    if mismatches:
        fail(
            "evaluation must use the same env_spacing as training; set env_spacing in "
            "eval.py's simulo.evaluate(...) call to the training value:\n- "
            + "\n- ".join(mismatches)
        )


def parse_asset_reference(reference: str, label: str) -> tuple[str, str, bool] | None:
    """Split a catalog reference into its kind, its name, and whether it omits a publisher.

    Returns None for a reference that names something other than a catalog asset. The
    assets column carries those too: `simulo/gpu-rl:2026.06` is a job runtime, and it has
    the same two-segment shape as the publisher-less asset reference
    `robot/f1tenth:v1`. The version is what separates them, because the catalog
    assigns asset versions as v1, v2, and so on while a runtime carries its image's
    calendar version. Every entry therefore has to name a version for this to decide
    anything.
    """
    body, separator, version = reference.partition(":")
    if not separator or not version:
        fail(f"{label} must name a version: {reference}")
    if not ASSET_VERSION_PATTERN.fullmatch(version):
        return None

    segments = body.split("/")
    if len(segments) == 2:
        kind, name = segments
        publisher_omitted = True
    elif len(segments) == 3:
        _publisher, kind, name = segments
        publisher_omitted = False
    else:
        fail(f"{label} must read [<publisher>/]<kind>/<name>:v<N>: {reference}")

    if kind not in CATALOG_KINDS:
        fail(f"{label} names the kind {kind!r}, which is not one of: {', '.join(CATALOG_KINDS)}")
    return kind, name, publisher_omitted


def declared_assets(entries: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    """Publisher-less catalog references, each mapped to the samples that name it.

    A reference with a publisher, such as `simulo/robot/cartpole:v1`, names somebody
    else's catalog and this repository ships nothing for it. A reference without one
    resolves against whichever organization the reader is signed in as, so the files to
    publish have to be here.
    """
    declared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for entry in entries:
        for reference in entry["assets"]:
            parsed = parse_asset_reference(reference, f"samples[{entry['slug']}].assets")
            if parsed is None:
                continue
            kind, name, publisher_omitted = parsed
            if publisher_omitted:
                declared[(kind, name)].append(entry["slug"])
    return declared


def present_assets() -> dict[tuple[str, str], Path]:
    """Every asset package directory in the tree, with its shape checked as it goes."""
    if not ASSETS_DIR.is_dir():
        return {}

    packages: dict[tuple[str, str], Path] = {}
    for kind_path in sorted(ASSETS_DIR.iterdir()):
        if kind_path.is_file() and kind_path.name == ASSETS_README:
            continue
        if not kind_path.is_dir():
            fail(f"assets/{kind_path.name} must be a directory named for an asset kind")
        if kind_path.name not in ASSET_KINDS:
            fail(
                f"assets/{kind_path.name}/ does not name an asset kind; "
                f"the accepted kinds are: {', '.join(ASSET_KINDS)}"
            )
        for asset_path in sorted(kind_path.iterdir()):
            if not asset_path.is_dir():
                fail(
                    f"assets/{kind_path.name}/{asset_path.name} must be a directory: one "
                    "asset is one directory, published as a whole"
                )
            has_entry = any(
                child.is_file() and child.suffix.lower() in ASSET_ENTRY_SUFFIXES
                for child in asset_path.iterdir()
            )
            if not has_entry:
                fail(
                    f"assets/{kind_path.name}/{asset_path.name}/ has no entry file at its "
                    f"root; the platform starts from one file ending in "
                    f"{', '.join(ASSET_ENTRY_SUFFIXES)}"
                )
            packages[(kind_path.name, asset_path.name)] = asset_path
    return packages


def validate_assets(entries: list[dict[str, Any]]) -> int:
    """Match the assets tree against the references the catalog declares, both ways."""
    declared = declared_assets(entries)
    packages = present_assets()

    missing = sorted(f"{kind}/{name}" for kind, name in set(declared) - set(packages))
    if missing:
        fail(
            "these references name no publisher, so they resolve against the reader's own "
            "organization and this repository has to ship the files to publish, but they "
            f"have no assets/<kind>/<name>/ directory: {', '.join(missing)}"
        )

    orphaned = sorted(f"{kind}/{name}" for kind, name in set(packages) - set(declared))
    if orphaned:
        fail(
            "no sample names these asset directories in its samples.toml assets list, so "
            f"nothing in this repository tells a reader to publish them: {', '.join(orphaned)}"
        )
    return len(packages)


def present_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The entries whose sample directory exists in this checkout."""
    return [entry for entry in entries if (SAMPLES_DIR / entry["slug"]).is_dir()]


def validate_readmes(entries: list[dict[str, Any]]) -> None:
    for entry in present_entries(entries):
        readme_path = SAMPLES_DIR / entry["slug"] / "README.md"
        current_heading = ""
        headings = [
            match.group(1).strip()
            for line in readme_path.read_text(encoding="utf-8").splitlines()
            if (match := re.fullmatch(r"##\s+(.+?)\s*", line))
        ]
        if headings != README_HEADINGS:
            fail(
                f"samples/{entry['slug']}/README.md level-two headings must be: "
                + ", ".join(README_HEADINGS)
            )
        for line_number, line in enumerate(readme_path.read_text(encoding="utf-8").splitlines(), 1):
            if match := re.fullmatch(r"##\s+(.+?)\s*", line):
                current_heading = match.group(1).strip()
            elif match := re.fullmatch(r"###\s+(Preview|Evaluate|Play)\s*", line):
                if current_heading != "Run it":
                    fail(
                        f"samples/{entry['slug']}/README.md:{line_number} must keep "
                        f"{match.group(1)!r} under the Run it heading"
                    )


def validate_index(entries: list[dict[str, Any]]) -> None:
    current = read_index_block(README_PATH.read_text(encoding="utf-8"))
    expected = render_index(entries)
    if current != expected:
        fail(
            "README.md generated index is stale; run python tools/validate_samples.py --write-index"
        )


def _installed_simulo_version(executable: str) -> str:
    # `simulo --version` prints "simulo X.Y.Z" and nothing else; --discover shells out
    # to this same executable to package every job, so reading its version the same way
    # (rather than importing simulo into this script's own interpreter) reports the
    # version that will actually run the jobs below, whatever environment installed it.
    result = subprocess.run([executable, "--version"], text=True, capture_output=True, check=False)
    if result.returncode != 0:
        fail(f"'{executable} --version' failed: {result.stderr.strip() or result.stdout.strip()}")
    output = result.stdout.strip()
    parts = output.split()
    if len(parts) != 2 or parts[0] != "simulo":
        fail(f"'{executable} --version' printed an unexpected shape: {output!r}")
    return parts[1]


def _packaged_jobs(package_root: Path) -> dict[str, Any]:
    """The jobs recorded in the one package an offline `simulo run` just wrote."""
    manifests = sorted(package_root.glob("packages/*/simulo.manifest.json"))
    if len(manifests) != 1:
        fail(f"expected one package manifest under {package_root}, found {len(manifests)}")
    try:
        jobs = json.loads(manifests[0].read_text(encoding="utf-8"))["jobs"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        fail(f"cannot read the jobs from {manifests[0]}: {error}")
    if not isinstance(jobs, dict):
        fail(f"the jobs in {manifests[0]} are not a mapping")
    return jobs


#: What `simulo run` prints when it refuses an ILTrainer job because no imitation-learning
#: runtime answers, as on any offline run. The client reads the loaded app's jobs first, so this
#: refusal proves the file loaded and declared an ILTrainer job.
IL_RUNTIME_UNAVAILABLE = "IL training is not available in this Simulo runtime yet."


def declared_job_names(path: Path) -> list[str]:
    """The names of the module-level functions an entry file decorates with `@<app>.job(...)`."""
    return sorted(
        node.name
        for node in parse_python(path).body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == "job"
            for decorator in node.decorator_list
        )
    )


def refused_as_imitation(entry_path: Path, result: subprocess.CompletedProcess[str]) -> bool:
    """Whether an offline run refused a demonstrations-trained sample only for its ILTrainer job."""
    output = f"{result.stdout}\n{result.stderr}"
    return trains_from_demonstrations(entry_path.parent) and IL_RUNTIME_UNAVAILABLE in output


def _discovered_training_jobs(
    slug: str, entry_path: Path, package_dir: Path, result: subprocess.CompletedProcess[str]
) -> dict[str, Any]:
    """The jobs an offline `simulo run` of a sample's entry file declared."""
    if result.returncode == 0:
        # The client refuses a file that declares no job or more than one, so a zero exit
        # means exactly one. The caller compares it with the catalog row.
        return _packaged_jobs(package_dir)
    if refused_as_imitation(entry_path, result):
        # No offline run packages an ILTrainer job, so the declaration is read from the
        # file instead of from a package manifest.
        print(f"{slug}: the client loads but does not package an ILTrainer job offline.")
        return {name: {"type": "train"} for name in declared_job_names(entry_path)}
    fail(
        f"discovery failed for {slug} with exit "
        f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
    )


def discover(entries: list[dict[str, Any]]) -> None:
    executable = shutil.which("simulo")
    if executable is None:
        fail("--discover requires the simulo command on PATH")

    installed_version = _installed_simulo_version(executable)
    print(f"Discovering against installed simulo {installed_version}.")

    environment = os.environ.copy()
    environment.pop("SIMULO_API_URL", None)
    environment.pop("SIMULO_API_TOKEN", None)
    environment.pop("SIMULO_ENV", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    checked = 0
    with tempfile.TemporaryDirectory(prefix="simulo-samples-home-") as home:
        environment["HOME"] = home
        for entry in present_entries(entries):
            entry_path = SAMPLES_DIR / entry["slug"] / ENTRY_FILE
            package_dir = entry_path.parent / ".simulo"
            # Start from an empty package directory so the manifest read below is the
            # one this run wrote.
            shutil.rmtree(package_dir, ignore_errors=True)
            try:
                checked += 1
                result = subprocess.run(
                    [executable, "run", str(entry_path.relative_to(ROOT))],
                    cwd=ROOT,
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                jobs = _discovered_training_jobs(entry["slug"], entry_path, package_dir, result)
                declared = entry["jobs"]
                if sorted(jobs) != declared:
                    fail(
                        f"samples.toml lists {declared} for {entry['slug']}, but "
                        f"{ENTRY_FILE} declares {sorted(jobs)}"
                    )
                (job,) = declared
                job_type = jobs[job].get("type") if isinstance(jobs[job], dict) else None
                print(f"Packaged {entry['slug']} job {job!r} of type {job_type!r}.")
            finally:
                shutil.rmtree(package_dir, ignore_errors=True)

            anomaly_path = entry_path.parent / ANOMALY_FILE
            if anomaly_path.is_file():
                try:
                    checked += 1
                    result = subprocess.run(
                        [executable, "run", str(anomaly_path.relative_to(ROOT))],
                        cwd=ROOT,
                        env=environment,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    if result.returncode != 0:
                        fail(
                            f"discovery failed for {entry['slug']}/{ANOMALY_FILE} with exit "
                            f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                        )
                    jobs = _packaged_jobs(package_dir)
                    job_types = [
                        job.get("type") if isinstance(job, dict) else None for job in jobs.values()
                    ]
                    if job_types != ["train"]:
                        fail(
                            f"{entry['slug']}/{ANOMALY_FILE} must declare one training job, "
                            f"found {job_types}"
                        )
                    print(f"Packaged {entry['slug']} anomaly job {next(iter(jobs))!r}.")
                finally:
                    shutil.rmtree(package_dir, ignore_errors=True)

            eval_path = entry_path.parent / EVAL_FILE
            if eval_path.is_file():
                try:
                    checked += 1
                    result = subprocess.run(
                        [
                            executable,
                            "run",
                            str(eval_path.relative_to(ROOT)),
                            "--policy",
                            "policy_brisk-heron-4f8k2m:best",
                        ],
                        cwd=ROOT,
                        env=environment,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    # An offline client cannot resolve a checkpoint, so evaluation stops after
                    # discovery and packaging. The manifest still proves the declared eval job.
                    checkpoint_refusal = "needs a cloud control plane to resolve the checkpoint"
                    if result.returncode != 1 or checkpoint_refusal not in result.stderr:
                        fail(
                            f"discovery failed for {entry['slug']}/{EVAL_FILE} with exit "
                            f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                        )
                    jobs = _packaged_jobs(package_dir)
                    job_types = [
                        job.get("type") if isinstance(job, dict) else None for job in jobs.values()
                    ]
                    if job_types != ["eval"]:
                        fail(
                            f"{entry['slug']}/{EVAL_FILE} must declare one eval job, "
                            f"found {job_types}"
                        )
                    print(
                        f"Packaged {entry['slug']} evaluation job {next(iter(jobs))!r}; "
                        "stopped at checkpoint resolution."
                    )
                finally:
                    shutil.rmtree(package_dir, ignore_errors=True)

            play_path = entry_path.parent / PLAY_FILE
            if play_path.is_file():
                try:
                    checked += 1
                    result = subprocess.run(
                        [
                            executable,
                            "run",
                            str(play_path.relative_to(ROOT)),
                            "--policy",
                            "policy_brisk-heron-4f8k2m:best",
                        ],
                        cwd=ROOT,
                        env=environment,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    # An offline client cannot resolve a checkpoint, so playback stops after
                    # discovery and packaging. The manifest still proves the declared play job.
                    checkpoint_refusal = "needs a cloud control plane to resolve the checkpoint"
                    if result.returncode != 1 or checkpoint_refusal not in result.stderr:
                        fail(
                            f"discovery failed for {entry['slug']}/{PLAY_FILE} with exit "
                            f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                        )
                    jobs = _packaged_jobs(package_dir)
                    job_types = [
                        job.get("type") if isinstance(job, dict) else None for job in jobs.values()
                    ]
                    if job_types != ["play"]:
                        fail(
                            f"{entry['slug']}/{PLAY_FILE} must declare one play job, "
                            f"found {job_types}"
                        )
                    print(
                        f"Packaged {entry['slug']} play job {next(iter(jobs))!r}; "
                        "stopped at checkpoint resolution."
                    )
                finally:
                    shutil.rmtree(package_dir, ignore_errors=True)

            preview_path = entry_path.parent / PREVIEW_FILE
            if not preview_path.is_file():
                continue
            try:
                checked += 1
                result = subprocess.run(
                    [executable, "run", str(preview_path.relative_to(ROOT))],
                    cwd=ROOT,
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if result.returncode != 0:
                    fail(
                        f"discovery failed for {entry['slug']}/{PREVIEW_FILE} with exit "
                        f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                    )
                jobs = _packaged_jobs(package_dir)
                job_types = [
                    job.get("type") if isinstance(job, dict) else None for job in jobs.values()
                ]
                if job_types != ["preview"]:
                    fail(
                        f"{entry['slug']}/{PREVIEW_FILE} must declare one preview job, "
                        f"found {job_types}"
                    )
                print(f"Packaged {entry['slug']} preview job {next(iter(jobs))!r}.")
            finally:
                shutil.rmtree(package_dir, ignore_errors=True)

    if checked == 0:
        print("Zero samples were checked.")
    else:
        print(f"Discovery packaged {checked} declared jobs without executing them.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--discover",
        action="store_true",
        help="package every declared job with the installed public client",
    )
    parser.add_argument(
        "--write-index",
        action="store_true",
        help="regenerate the README index from samples.toml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        entries = [validate_entry(entry, index) for index, entry in enumerate(load_catalog())]
        validate_directories(entries)
        assets = validate_assets(entries)
        if entries:
            validate_readmes(entries)
            validate_evaluations(entries)
            validate_env_spacing(entries)
        if args.write_index:
            write_index(entries)
        validate_index(entries)
        if args.discover:
            discover(entries)
        elif not present_entries(entries):
            print("Zero samples were checked.")
        else:
            noun = "asset" if assets == 1 else "assets"
            print(f"Structure checked {len(present_entries(entries))} samples and {assets} {noun}.")
    except (OSError, ValidationError) as error:
        print(f"Check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
