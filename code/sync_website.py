"""Copy Blog 11 and its display assets into the sibling Quarto website."""
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT.parent / "website1"
FILES = (
    "index.qmd",
    "results/_diagnostics.md",
    "results/impulse_responses.png",
    "results/mcmc_traces.png",
)


def main():
    if not (SITE / "_quarto.yml").is_file():
        raise FileNotFoundError(f"Cannot find the Quarto website in {SITE}")
    post = SITE / "blog/posts/post11"
    (post / "results").mkdir(parents=True, exist_ok=True)
    for name in FILES:
        copy2(ROOT / name, post / name)
    print(f"Copied {len(FILES)} files to {post}")


if __name__ == "__main__":
    main()
