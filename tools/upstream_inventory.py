#!/usr/bin/env python3
"""Print the pins this checkout carries; imports no runtime and no network."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
    upstream = data["upstream"]
    print("package      %s %s" % (data["package"], data["version"]))
    print("framework    %s @ %s" % (data["framework_source"]["version"], data["framework_source"]["commit"]))
    print("upstream     %s %s @ %s" % (upstream["package"], upstream["default_version"], upstream["commit"]))
    print("admitted     " + ", ".join(upstream["admitted_versions"]))
    print("apis         %d public, %d in the training probe" % (
        len(data["apis"]["public"]), len(data["apis"]["training_probe"])))


if __name__ == "__main__":
    main()
