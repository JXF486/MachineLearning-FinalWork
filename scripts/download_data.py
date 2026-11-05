"""下载 Framingham 教学 CSV 并记录来源（URL、日期、大小、SHA-256、版本信息）。

用法:
    python scripts/download_data.py [--force] [--url <备用地址>]

规则:
- 目标文件 data/raw/framingham.csv 已存在时默认不覆盖，除非 --force；
- 校验 HTTP 状态码与内容（拒绝 HTML 错误页），Pandas 复核表头；
- 主地址失败时允许使用显式传入的公开镜像地址，但必须记录实际 URL 与原因；
- 计算并写入 SHA-256 到 data/raw/SOURCE.md。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from b1_framingham.utils import sha256_of_file  # noqa: E402

PRIMARY_URL = "https://raw.githubusercontent.com/stanford-mse-125/book/main/data/framingham/framingham.csv"
README_URL = "https://github.com/stanford-mse-125/book/blob/main/data/framingham/README.md"
API_COMMITS_URL = (
    "https://api.github.com/repos/stanford-mse-125/book/commits"
    "?path=data/framingham/framingham.csv&per_page=1"
)
TARGET = PROJECT_ROOT / "data" / "raw" / "framingham.csv"
EXPECTED_HEADER_TOKENS = ["male", "age", "TenYearCHD"]
MIN_BYTES = 50_000
REQUIRED_COLS = [
    "male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP",
    "diaBP", "BMI", "heartRate", "glucose", "TenYearCHD",
]


def fetch(url: str, timeout: int = 60, retries: int = 3, headers: dict | None = None) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers or {"User-Agent": "b1-framingham-project/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP 状态码 {resp.status}（期望 200）")
                return resp.read()
        except Exception as exc:  # 网络错误重试
            last_exc = exc
            print(f"[download] 第 {attempt}/{retries} 次尝试失败: {exc}")
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"下载失败（已重试 {retries} 次）: {last_exc}")


def validate_content(raw: bytes) -> None:
    if len(raw) < MIN_BYTES:
        raise RuntimeError(f"文件过小（{len(raw)} 字节），疑似错误页或截断。")
    head = raw[:4096].decode("utf-8", errors="replace").lstrip()
    if head.lower().startswith("<!doctype") or head.lower().startswith("<html"):
        raise RuntimeError("返回内容为 HTML 页面而非 CSV（可能是 GitHub 错误页），拒绝保存。")
    first_line = head.splitlines()[0]
    first_line_lower = first_line.lower()
    missing = [t for t in EXPECTED_HEADER_TOKENS if t.lower() not in first_line_lower]
    if missing:
        raise RuntimeError(f"CSV 表头缺少预期字段标记 {missing}，表头行: {first_line[:200]}")


def fetch_latest_commit() -> dict:
    """尽力获取数据文件最近一次提交信息（失败不阻塞下载）。"""
    try:
        raw = fetch(API_COMMITS_URL, timeout=15, retries=1,
                    headers={"User-Agent": "b1-framingham-project/0.1", "Accept": "application/vnd.github+json"})
        data = json.loads(raw)
        if isinstance(data, list) and data:
            c = data[0]
            return {
                "sha": c.get("sha"),
                "date": (c.get("commit") or {}).get("committer", {}).get("date"),
                "message": ((c.get("commit") or {}).get("message") or "")[:200],
            }
    except Exception as exc:
        return {"error": f"获取提交信息失败（不影响数据本身）: {exc}"}
    return {"error": "GitHub API 返回空列表"}


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 Framingham 教学 CSV")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    parser.add_argument("--url", default=None, help="备用下载地址（主地址失败时使用，将记录到 SOURCE.md）")
    args = parser.parse_args()

    if TARGET.exists() and not args.force:
        sha = sha256_of_file(TARGET)
        print(f"[download] 文件已存在，默认不覆盖: {TARGET}")
        print(f'[download] 现有文件 SHA-256: {sha}')
        print("[download] 如需重新下载请加 --force")
        return 0

    url_used = PRIMARY_URL
    reason = "主地址（Stanford MSE 125 指定地址）"
    try:
        print(f"[download] 正在从主地址下载: {PRIMARY_URL}")
        raw = fetch(PRIMARY_URL)
    except Exception as exc:
        if not args.url:
            print(f"[download] 主地址失败: {exc}")
            print("[download] 请检查 README 说明页后，用 --url <备用镜像> 显式提供备用地址。")
            print(f"[download] 说明页: {README_URL}")
            return 2
        url_used = args.url
        reason = f"主地址失败（{exc}），改用显式提供的备用地址"
        print(f"[download] 改用备用地址: {url_used}")
        raw = fetch(url_used)

    validate_content(raw)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(raw)
    print(f"[download] 已保存: {TARGET}（{len(raw):,} 字节）")

    # Pandas 复核表头与可读性
    df = pd.read_csv(TARGET)
    cols = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLS if c not in cols]
    if missing_cols:
        print(f"[download][警告] 下载的 CSV 缺少预期字段: {missing_cols}；请人工核对数据版本！")
    print(f"[download] Pandas 复核: {df.shape[0]} 行 × {df.shape[1]} 列")

    sha256 = sha256_of_file(TARGET)
    commit = fetch_latest_commit()
    size_kb = len(raw) / 1024

    source_md = f"""# 数据来源记录（SOURCE.md）

## 文件
- 路径: `data/raw/framingham.csv`
- 大小: {len(raw):,} 字节（约 {size_kb:.1f} KB）
- SHA-256: `{sha256}`
- 行数 × 列数: {df.shape[0]} × {df.shape[1]}

## 下载信息
- 下载日期: {time.strftime('%Y-%m-%d %H:%M:%S')}
- 实际下载 URL: <{url_used}>
- 采用原因: {reason}
- 数据说明页（未直接下载，作为来源佐证）: <{README_URL}>
- 仓库最近一次触及该文件的提交: {json.dumps(commit, ensure_ascii=False)}

## 版本与用途声明
- 本文件是 **Framingham Heart Study 十年冠心病风险预测教学子集**（常见约 4,240 行版本）
  的公开 GitHub 教学镜像，来自 Stanford MSE 125 课程资料所指向的公开流通版本。
- 它 **不是** Framingham Heart Study 的完整原始研究数据库，仅用于课程机器学习实验。
- 原始 CSV 为只读输入，任何处理不得覆盖或修改本文件；派生数据一律写入 `data/processed/`。
- 三名项目成员统一使用本文件（以 SHA-256 为准），禁止各自下载不同镜像后混合结果。
"""
    source_path = TARGET.parent / "SOURCE.md"
    source_path.write_text(source_md, encoding="utf-8")
    print(f"[download] 来源记录已写入: {source_path}")
    print(json.dumps({"url": url_used, "size_bytes": len(raw), "sha256": sha256,
                      "rows": int(df.shape[0]), "cols": int(df.shape[1])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
