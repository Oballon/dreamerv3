#!/usr/bin/env bash
# 同一 Issue 的报告使用版本校验和文件锁更新，仅操作本地 logs。
set -euo pipefail
umask 077
die() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# -ge 2 ]] || die '用法：agent_report.sh read N | write N VERSION（正文从 stdin 读取）'
action=$1
number=$2
[[ $number =~ ^[1-9][0-9]*$ ]] || die '无效 Issue 编号'
case "$action" in
    read) [[ $# -eq 2 ]] || die 'read 只接受 Issue 编号' ;;
    write) [[ $# -eq 3 && ( $3 == MISSING || $3 =~ ^[0-9a-f]{64}$ ) ]] || die 'write 需要 read 返回的 VERSION' ;;
    *) die '未知操作' ;;
esac
command -v flock >/dev/null || die '缺少 flock；停止更新，不直接覆盖报告。'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
dir="$root/logs"
mkdir -p -- "$dir"
report="$dir/agent-issue-$number.md"
lock="$dir/.agent-issue-$number.lock"

# 单独的锁文件不可删除或替换；报告本体使用同目录原子替换。
exec 9>>"$lock"
flock -x -w 5 9 || die '报告正被其他会话更新，请稍后重新读取。'
[[ ! -L "$report" && ( ! -e "$report" || -f "$report" ) ]] || die '报告路径不是普通文件。'
version=MISSING
if [[ -f "$report" ]]; then
    version=$(sha256sum < "$report")
    version=${version%% *}
fi
if [[ $action == read ]]; then
    printf 'VERSION %s\n' "$version"
    if [[ -f "$report" ]]; then cat -- "$report"; fi
    exit 0
fi

[[ $3 == "$version" ]] || die '报告版本已变化：重新 read，合并新增证据后再 write。'
tmp=$(mktemp "$dir/.agent-issue-$number.XXXXXX.tmp")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp"
bytes=$(wc -c < "$tmp")
(( bytes > 0 && bytes <= 65536 )) || die '报告为空或超过 station 的 64 KiB 上限。'
if [[ -f "$report" ]] && cmp -s -- "$tmp" "$report"; then
    printf '报告内容未变化：%s\n' "$report"
    exit 0
fi
mv -f -- "$tmp" "$report"
printf '报告已更新：%s\n' "$report"
