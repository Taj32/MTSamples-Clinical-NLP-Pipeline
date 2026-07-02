# generate_docker_requirements.py

# Packages to exclude entirely (Windows-only, dev tools, or handled separately)
EXCLUDE_PACKAGES = {
    "pywin32", "pywinpty", "colorama",
    "en-core-sci-md", "en-ner-bc5cdr-md", "en-core-med7-lg",
    "torch", "torchvision", "torchaudio",
    "debugpy", "ipykernel", "ipython", "ipython-pygments-lexers",
    "jupyter-client", "jupyter-core", "comm", "nest-asyncio2",
    "matplotlib-inline", "jedi", "parso", "stack-data",
    "executing", "asttokens", "pure-eval", "prompt-toolkit",
    "pyzmq", "traitlets",
    "scispacy",    # move here from UNPIN_PACKAGES — handled explicitly in Dockerfile
}

# Packages where we drop the pinned version and let pip resolve
# (these have cross-package conflicts when pinned)
UNPIN_PACKAGES = {
    "typer", "typer-slim", "huggingface-hub",
    "setuptools", "pip",
    "spacy", "spacy-legacy", "spacy-loggers",  # add these
    "medspacy", "pyrush",                        # add these
    "thinc", "confection",                       # add these (spaCy internals)
    "numpy", "shap",
    #"scispacy",    # add this

}

with open("requirements.txt", encoding="utf-16") as f:
    lines = f.readlines()

docker_reqs = []
for line in lines:
    clean = line.strip()
    if not clean or clean.startswith("#"):
        continue

    pkg = clean.split("==")[0].split("@")[0].strip().lower().replace("_", "-")

    # Skip excluded packages
    if any(exc.lower().replace("_", "-") in pkg for exc in EXCLUDE_PACKAGES):
        continue

    # Skip CUDA-specific wheels
    if "+cu" in clean:
        continue

    # Strip +cpu suffix if present
    if "+cpu" in clean:
        pkg_name = clean.split("==")[0]
        version  = clean.split("==")[1].split("+")[0]
        clean    = f"{pkg_name}=={version}"

    # For conflicting packages, keep name but drop version pin
    if any(u.lower().replace("_", "-") in pkg for u in UNPIN_PACKAGES):
        clean = pkg  # just the package name, no version

    docker_reqs.append(clean)

# Deduplicate (unpin may create duplicates)
seen = set()
deduped = []
for line in docker_reqs:
    key = line.split("==")[0].lower()
    if key not in seen:
        seen.add(key)
        deduped.append(line)

with open("requirements.docker.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(deduped) + "\n")

print(f"Generated requirements.docker.txt with {len(deduped)} packages")
print("Unpinned packages (letting pip resolve):")
for line in deduped:
    if "==" not in line and line.strip():
        print(f"  {line}")