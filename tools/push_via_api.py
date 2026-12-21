#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/push_via_api.py —— 当 github.com 直连被阻断时的推送备用通道

背景：
    本机到 github.com:443 的连接会被阻断（TCP 能连上，TLS 握手超时），
    但 api.github.com 正常，因此 `git push` 永远失败。
    本脚本改用 GitHub 的 Git Data API（走 api.github.com）把本地未推送的提交重建后推上去，
    保留每个提交的原始作者、时间与提交信息，git log 里看到的分工记录不受影响。

令牌（三选一，按优先级）：
    1) 命令行 --token ghp_xxx
    2) 环境变量 GITHUB_TOKEN
    3) 文件 tools/.token（内容只有一行令牌；已加入 .gitignore，切勿提交）

用法（项目根目录）：
    python tools/push_via_api.py                      # 推送全部分支上的未推提交
    python tools/push_via_api.py --branch main
    python tools/push_via_api.py --dry-run            # 只打印将要推送的提交，不发请求
    python tools/push_via_api.py --token ghp_xxx

注意：
    - 推送成功后，本地的 origin/main 跟踪引用会与远端不一致（提交对象由 API 重建，哈希不同）。
      等网络恢复时执行一次 `git fetch origin` 即可对齐，之后继续正常用 git push。
    - 不要在没有 fetch 的情况下直接 git push，会被判为 non-fast-forward。
"""

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN_FILE = os.path.join(REPO, "tools", ".token")


# ---------------------------------------------------------------- git 调用
def find_git():
    """优先环境变量 GIT_EXE，其次 PATH，最后尝试项目自带的 MinGit"""
    if os.environ.get("GIT_EXE") and os.path.exists(os.environ["GIT_EXE"]):
        return os.environ["GIT_EXE"]
    found = shutil.which("git")
    if found:
        return found
    for p in (r"D:\m\tools\MinGit\cmd\git.exe", r"C:\Program Files\Git\cmd\git.exe"):
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 git，请设置环境变量 GIT_EXE 指向 git.exe")


GIT = find_git()


def git(*args, binary=False, check=True):
    r = subprocess.run([GIT] + list(args), cwd=REPO, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace").strip())
    if binary:
        return r.stdout
    return r.stdout.decode("utf-8", "replace").strip()


# ---------------------------------------------------------------- 仓库与令牌
def parse_remote():
    """从 origin 地址解析 owner/repo"""
    url = git("remote", "get-url", "origin")
    u = url.replace("git@github.com:", "").replace("https://github.com/", "")
    if u.endswith(".git"):
        u = u[:-4]
    parts = [p for p in u.split("/") if p]
    if len(parts) < 2:
        raise SystemExit(f"无法从 origin 解析仓库名: {url}")
    return parts[-2], parts[-1]


def read_token(cli_token=None):
    if cli_token:
        return cli_token.strip()
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"].strip()
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "r", encoding="utf-8") as f:
            t = f.read().strip()
        if t:
            return t
    raise SystemExit(
        "缺少 GitHub 令牌。三种方式任选：\n"
        "  --token ghp_xxx\n"
        "  设置环境变量 GITHUB_TOKEN\n"
        f"  把令牌写进 {TOKEN_FILE}（该文件已在 .gitignore 中）"
    )


# ---------------------------------------------------------------- API
class GitHub:
    def __init__(self, owner, repo, token):
        self.base = f"https://api.github.com/repos/{owner}/{repo}"
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "tomato-push-helper",
            "Content-Type": "application/json",
        }

    def call(self, method, path, data=None, tries=4):
        body = json.dumps(data).encode() if data is not None else None
        last = None
        for i in range(tries):
            try:
                req = urllib.request.Request(self.base + path, data=body,
                                             method=method, headers=self.headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode()) if raw else {}
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code < 500 and e.code != 429:
                    raise RuntimeError(f"{method} {path} -> {e.code}: {detail}")
                last = f"{e.code}: {detail}"
            except Exception as e:                     # 网络抖动，退避重试
                last = str(e)
            time.sleep(2 * (i + 1))
        raise RuntimeError(f"{method} {path} 重试 {tries} 次仍失败: {last}")


# ---------------------------------------------------------------- 提交重建
def list_tree(commit):
    """列出提交的全部 blob：[(path, mode, sha)]，用 -z 避免中文路径被转义"""
    out = subprocess.run([GIT, "ls-tree", "-r", "-z", commit], cwd=REPO, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode("utf-8", "replace"))
    items = []
    for raw in out.stdout.split(b"\0"):
        if not raw:
            continue
        head, path = raw.split(b"\t", 1)
        mode, typ, sha = head.decode().split()
        if typ == "blob":
            items.append((path.decode("utf-8", "surrogateescape"), mode, sha))
    return items


def commit_meta(commit):
    """作者/提交者/时间/信息，保持原样"""
    parts = git("log", "-1", "--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI", commit).split("\x00")
    return {
        "author": {"name": parts[0], "email": parts[1], "date": parts[2]},
        "committer": {"name": parts[3], "email": parts[4], "date": parts[5]},
        "message": git("log", "-1", "--format=%B", commit),
    }


def push_commit(gh, commit, parent, quiet=False):
    """把单个提交重建到远端，返回新提交 sha"""
    entries, uploaded = [], 0
    for path, mode, sha in list_tree(commit):
        # 全部上传：blob 内容寻址，远端已有的会返回同一 sha，重复上传无副作用，
        # 也避免因中文路径/重命名判断失误而漏传
        content = subprocess.run([GIT, "cat-file", "blob", sha], cwd=REPO, capture_output=True).stdout
        gh.call("POST", "/git/blobs",
                {"content": base64.b64encode(content).decode(), "encoding": "base64"})
        uploaded += 1
        entries.append({"path": path, "mode": mode, "type": "blob", "sha": sha})

    tree = gh.call("POST", "/git/trees", {"tree": entries})
    meta = commit_meta(commit)
    new = gh.call("POST", "/git/commits", {
        "message": meta["message"],
        "tree": tree["sha"],
        "parents": [parent],
        "author": meta["author"],
        "committer": meta["committer"],
    })
    if not quiet:
        print(f"    {git('log','-1','--format=%h %s', commit)}  "
              f"blob {uploaded}  -> {new['sha'][:8]}")
    return new["sha"], uploaded


def has_object(sha):
    r = subprocess.run([GIT, "cat-file", "-e", f"{sha}^{{commit}}"], cwd=REPO, capture_output=True)
    return r.returncode == 0


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="通过 GitHub API 推送，绕过 github.com 直连阻断")
    ap.add_argument("--branch", default=None, help="分支名，默认当前分支")
    ap.add_argument("--token", default=None, help="GitHub 令牌（也可用 GITHUB_TOKEN 或 tools/.token）")
    ap.add_argument("--dry-run", action="store_true", help="只显示将要推送的提交")
    args = ap.parse_args()

    branch = args.branch or git("rev-parse", "--abbrev-ref", "HEAD")
    owner, repo = parse_remote()
    print(f"仓库 {owner}/{repo}  分支 {branch}")

    token = read_token(args.token)
    gh = GitHub(owner, repo, token)

    ref = gh.call("GET", f"/git/ref/heads/{branch}")
    remote_sha = ref["object"]["sha"]
    head = git("rev-parse", "HEAD")
    print(f"远端 head {remote_sha[:8]} | 本地 HEAD {head[:8]}")

    if remote_sha == head:
        print("已经同步，无需推送")
        return 0

    if has_object(remote_sha):
        commits = git("rev-list", "--reverse", f"{remote_sha}..HEAD").splitlines()
    else:
        # 远端最新提交本地没有（上次 API 推送留下的分叉），只能把 HEAD 快照叠加上去
        print("本地缺少远端最新提交对象（网络恢复后建议先 git fetch 对齐），"
              "本次以远端 head 为父提交、用本地 HEAD 的快照生成一个提交")
        commits = [head]

    if not commits:
        print("没有需要推送的提交")
        return 0

    print(f"待推提交 {len(commits)} 个：")
    for c in commits:
        print("  ", git("log", "-1", "--format=%h %an  %s", c))

    if args.dry_run:
        print("（dry-run，未发送任何请求）")
        return 0

    parent = remote_sha
    total = 0
    for c in commits:
        parent, n = push_commit(gh, c, parent)
        total += n

    gh.call("PATCH", f"/git/refs/heads/{branch}", {"sha": parent, "force": False})
    print(f"\n推送完成：{branch} -> {parent[:8]}，共上传 {total} 个 blob")
    print("提示：网络恢复后执行 `git fetch origin` 让本地跟踪引用对齐，之后可继续用 git push")
    return 0


if __name__ == "__main__":
    sys.exit(main())