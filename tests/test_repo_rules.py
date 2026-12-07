"""저장소 규칙 (CLAUDE.md '꼭 지킬 규칙')을 자동으로 확인한다."""

from pathlib import Path

from clipcaption.identity import IDENTITY_FILE_NAME, get_identity

REPO_ROOT = Path(__file__).resolve().parents[1]

# 프로그램 이름을 직접 적으면 안 되는 폴더 (코드·설치 스크립트·플러그인)
CODE_DIRS = ["src", "premiere-plugin", "installer", "scripts", "tests"]
SKIP_SUFFIXES = {".md", ".png", ".jpg", ".ico", ".icns", ".ccx", ".zip"}
SKIP_DIR_NAMES = {"__pycache__", "node_modules", ".pytest_cache"}


def _code_files():
    for dir_name in CODE_DIRS:
        base = REPO_ROOT / dir_name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
                continue
            if SKIP_DIR_NAMES.intersection(path.relative_to(REPO_ROOT).parts):
                continue
            yield path


def test_app_name_is_not_hardcoded():
    """이름은 app-identity.toml 한 곳에서만 정의한다 (SPEC.md 11장)."""
    name_words = [w.lower() for w in get_identity().app_name.split() if len(w) >= 4]
    offenders = []
    for path in _code_files():
        if path.name == IDENTITY_FILE_NAME:
            continue
        try:
            text = path.read_text(encoding="utf-8").lower()
        except UnicodeDecodeError:
            continue
        if any(word in text for word in name_words):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, (
        "프로그램 이름이 직접 적혀 있음 → get_identity().app_name 을 쓰세요: " + ", ".join(offenders)
    )


def test_test_media_is_ignored_by_git():
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/test-media/" in lines


def test_required_files_exist():
    for name in ["SPEC.md", "CLAUDE.md", "README.md", "LICENSE", IDENTITY_FILE_NAME]:
        assert (REPO_ROOT / name).is_file(), name


def test_readme_starts_with_experimental_notice():
    """README 맨 위에 시험적 프로그램 고지 (SPEC.md 11장)."""
    head = (REPO_ROOT / "README.md").read_text(encoding="utf-8")[:600]
    assert "시험적인 프로그램" in head and "experimental program" in head
