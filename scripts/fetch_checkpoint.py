#!/usr/bin/env python3
"""
Fetch a checkpoint from a remote node into the shared models directory.

Usage:
    scripts/fetch_checkpoint.py SRC_DIR OUT_DIR [--dry-run]

    SRC_DIR  Substring to search for under the outputs directory on each node
             (e.g. "2026-02-23" or "2026-02-23/10-16-15")
    OUT_DIR  Destination relative to the models root, e.g. "bc/run1"
             Full path will be: /homes/80/shashank/llm-hanabi/runs/models/<OUT_DIR>

Environment variables:
    NODES               Space-separated list of nodes (default: f1..f13, excl f7 f12)
    SSH_CONNECT_TIMEOUT SSH ConnectTimeout in seconds (default: 3)

Examples:
    scripts/fetch_checkpoint.py 2026-02-23/10-16-15 bc/run1
    NODES="f1 f2" scripts/fetch_checkpoint.py 2026-02-23 bc/run1
"""

import os
import sys
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

SEARCH_ROOT = "/homes/80/shashank"
# New checkpoint copies go to generated run storage outside source packages.
CHECKPOINT_STORAGE_SUFFIX = "runs"
DEFAULT_NODES = [
    # "f1",
    # "f2",
    # "f3",
    # "f4",
    # "f5",
    # "f6",
    # "f7",  # excluded
    "f8",
    "f9",
    "f10",
    "f11",
    # "f12",  # excluded
    "f13",
]
SSH_CONNECT_TIMEOUT = int(os.environ.get("SSH_CONNECT_TIMEOUT", "3"))


def ssh_find(node, src_dir):
    """Return matching directories on one node, or None on SSH failure.

    Args:
        node: SSH host alias to search.
        src_dir: Substring to match within remote output directories.

    Returns:
        Node and matching paths, or the node and None when SSH fails.
    """
    # Search the existing output tree without changing its contents.
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT}",
        node,
        f"find '{SEARCH_ROOT}' -type d -path '*/outputs/*{src_dir}*' 2>/dev/null || true",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=SSH_CONNECT_TIMEOUT + 2)
        if result.returncode != 0:
            return node, None  # SSH connection failed
        matches = [m for m in result.stdout.strip().splitlines() if m]
        return node, matches
    except subprocess.TimeoutExpired:
        return node, None
    except Exception:
        return node, None


def search_all_nodes(src_dir, nodes):
    """Search all nodes in parallel and keep the first match per node.

    Args:
        src_dir: Substring identifying the requested output directory.
        nodes: SSH aliases to inspect concurrently.

    Returns:
        Matching node/path pairs and the nodes whose SSH searches failed.
    """
    # Keep completion order and failed-node reporting consistent with the search.
    results = []
    errors = []

    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        futures = {pool.submit(ssh_find, node, src_dir): node for node in nodes}
        for future in as_completed(futures):
            node, matches = future.result()
            if matches is None:
                errors.append(node)
            elif matches:
                results.append((node, matches[0]))  # take first match per node

    return results, errors


def _project_root(src_path):
    """Locate the checkout containing an existing or newly generated output.

    Args:
        src_path: Matched output directory on the remote node.

    Returns:
        Checkout path before a recognized source or output directory.
    """
    # Existing remote outputs may predate local storage cleanup; only reads use
    # these historical markers, while every new copy goes into runs.
    for relative_root in (
        CHECKPOINT_STORAGE_SUFFIX, "artifacts/legacy-obl/obl_train",
        "src/obl/obl_train", "src/rl", "outputs",
    ):
        marker = f"/{relative_root}/"
        if marker in src_path:
            return src_path.split(marker)[0]
    return src_path


def run_remote(node, src_path, out_dir, store, dry_run):
    """SSH into a node, sync, then copy the output into checkpoint storage.

    Args:
        node: SSH alias containing the selected output.
        src_path: Existing remote output directory to copy.
        out_dir: Destination relative to the checkpoint store.
        store: Established models or pipeline_models storage directory.
        dry_run: Whether to print the command without executing it.
    """
    # Find the remote checkout, then copy into its generated run storage.
    project_root = _project_root(src_path)
    dest_root = f"{project_root}/{CHECKPOINT_STORAGE_SUFFIX}/{store}"
    full_out = f"{dest_root}/{out_dir}"
    sync_mode = "pipeline" if store == "pipeline_models" else "models"
    remote_cmd = " && ".join([
        f"cd '{project_root}'",
        f"bash scripts/aws_sync.sh {sync_mode}",
        f"mkdir -p '{full_out}'",
        f"cp -r '{src_path}/.' '{full_out}/'",
    ])

    print(f"\nNode:    {node}")
    print(f"Source:  {src_path}")
    print(f"Dest:    {full_out}")
    print(f"Command: {remote_cmd}\n")

    if dry_run:
        print("[dry-run] skipping execution")
        return

    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT}",
        node,
        remote_cmd,
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ERROR: remote command failed with exit code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)

    print(f"\nDone. Checkpoint saved to {full_out} on {node} (store: {store}).")


def parse_args():
    """Parse the checkpoint search and destination arguments.

    Returns:
        Parsed command-line arguments.
    """
    # Preserve the positional interface and explicit dry-run option.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src_dir", help="Substring to search for in outputs/ (e.g. 2026-02-23/10-16-15)")
    parser.add_argument("out_dir", help="Destination subdir, e.g. bc/run1")
    parser.add_argument("--pipeline", action="store_true",
                        help="Store into pipeline_models/ instead of models/")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be done without executing")
    return parser.parse_args()


def main():
    """Find an output directory and copy the selected checkpoint on its node."""
    # Search configured nodes, report failures, and preserve first-match selection.
    args = parse_args()
    nodes = os.environ.get("NODES", "").split() or DEFAULT_NODES

    print(f"Searching for: {args.src_dir}")
    print(f"Search root:   {SEARCH_ROOT}")
    print(f"Nodes:         {' '.join(nodes)}\n")

    matches, errors = search_all_nodes(args.src_dir, nodes)

    if errors:
        print(f"SSH failed on: {', '.join(errors)}", file=sys.stderr)

    if not matches:
        print("No matches found.", file=sys.stderr)
        sys.exit(1)

    if len(matches) > 1:
        print(f"Found on multiple nodes, using first match:")
        for node, path in matches:
            print(f"  {node}: {path}")

    node, src_path = matches[0]
    store = "pipeline_models" if args.pipeline else "models"
    print(f"Using: {node}: {src_path}")
    print(f"Store: {store}")

    run_remote(node, src_path, args.out_dir, store, args.dry_run)


if __name__ == "__main__":
    main()
