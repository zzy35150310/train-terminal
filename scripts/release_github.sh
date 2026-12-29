#!/usr/bin/env bash
# 用法: bash scripts/release_github.sh <版本号> "更新说明"
#
# 规则：
# - 每个版本都建 GitHub Release 永久保留，旧版不删
# - 本地 dist/ 只留最新版的安装包（源码 zip + sha256）
# - 发版前请先把 traint/__init__.py 与 pyproject.toml 的版本号改成一致
set -euo pipefail

VERSION="${1:?用法: bash scripts/release_github.sh <版本号> \"更新说明\"}"
NOTES="${2:-版本 $VERSION}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

REPO="zzy35150310/train-terminal"
TAG="v$VERSION"
PKG="train-terminal-$VERSION"
DIST="$ROOT/dist"

CODE_VERSION="$(python3 -c 'import sys; sys.path.insert(0, "."); import traint; print(traint.__version__)')"
if [ "$CODE_VERSION" != "$VERSION" ]; then
  echo "错误：版本号不一致：参数是 $VERSION，traint/__init__.py 是 $CODE_VERSION" >&2
  exit 1
fi

# 提交并推送当前代码
if ! git diff --quiet || ! git diff --cached --quiet || [ -n "$(git ls-files --others --exclude-standard)" ]; then
  git add -A
  git commit -m "release: $TAG $NOTES"
fi
git push origin HEAD

# 打包源码（排除本地数据、缓存和 dist）
rm -rf "$DIST/$PKG" "$DIST/$PKG.zip" "$DIST/$PKG.zip.sha256"
mkdir -p "$DIST/$PKG"
rsync -a \
  --exclude '.git' --exclude 'data' --exclude 'exports' --exclude 'dist' \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
  ./ "$DIST/$PKG/"
(cd "$DIST" && zip -qr "$PKG.zip" "$PKG" && rm -rf "$PKG")
unzip -tq "$DIST/$PKG.zip" >/dev/null
(cd "$DIST" && shasum -a 256 "$PKG.zip" > "$PKG.zip.sha256")

# 创建 Release（已存在则只提示）
if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "Release $TAG 已存在，跳过创建；如需重发请先手动删除该 Release。"
else
  gh release create "$TAG" "$DIST/$PKG.zip" "$DIST/$PKG.zip.sha256" \
    --repo "$REPO" \
    --title "训练终端 $TAG" \
    --notes "$NOTES"
fi

# 本地 dist 只留最新版
for old in "$DIST"/*; do
  [ -e "$old" ] || continue
  base="$(basename "$old")"
  if [ "$base" != "$PKG.zip" ] && [ "$base" != "$PKG.zip.sha256" ]; then
    rm -rf "$old"
  fi
done

echo "已发布：https://github.com/$REPO/releases/tag/$TAG"
echo "本地最新包：$DIST/$PKG.zip"