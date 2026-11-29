"""Sphinx configuration for the serron documentation (Read the Docs)."""

from __future__ import annotations

import os
import sys
import tomllib
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from sphinx.application import Sphinx

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
PACKAGE = os.path.join(ROOT, "packages", "serron")

# Import the package from source. The compiled '_C' extension is not built for the docs,
# so the module that loads it is replaced with a stub; autodoc only needs the Python code.
sys.path.insert(0, os.path.join(PACKAGE, "torch-ext"))
sys.path.insert(0, os.path.join(DOCS, "_ext"))
sys.modules["serron._cmake_ops"] = mock.MagicMock()

import serron  # noqa: E402

with open(os.path.join(PACKAGE, "pyproject.toml"), "rb") as _f:
    _pyproject = tomllib.load(_f)["project"]

project = "serron"
author = "Vedran Hrabar"
copyright = "2026, Vedran Hrabar"
release = serron.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "serron_seo",
]

exclude_patterns = ["_build", ".venv*", "Thumbs.db", ".DS_Store"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["colon_fence"]

autoclass_content = "both"
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

html_theme = "furo"
html_title = f"serron {release}"
html_static_path = ["_static"]
html_css_files = ["seo.css"]
templates_path = ["_templates"]
html_theme_options = {
    # "edit this page" and "view source" buttons on every page
    "source_repository": "https://github.com/vhrabar/serron/",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/vhrabar/serron",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
                '<path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
                "0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 "
                "1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 "
                "0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 "
                ".27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 "
                "3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"
                '"></path></svg>'
            ),
            "class": "",
        },
    ],
}

# Read the Docs sets the canonical URL of the version being built; the canonical link, sitemap, llms.txt and
# JSON-LD use it.
seo_fallback_url = "https://serron.readthedocs.io/en/latest/"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", seo_fallback_url)
seo_description = _pyproject["description"]
seo_keywords = _pyproject["keywords"]
seo_author_url = "https://github.com/vhrabar"
seo_repository = "https://github.com/vhrabar/serron"
seo_languages = ["Python", "C++", "CUDA", "HIP"]
seo_runtime = "Python 3.12+, PyTorch 2.13+"
seo_license_url = "https://spdx.org/licenses/MIT.html"
seo_google_site_verification = "qQXO5-7zT266AqTIp5GNKyrSAW7w07OSj01A-yBlr-k"
seo_summary = """
serron is a mathematical morphology library for PyTorch (import name `serron`). Install with `pip install serron`.
It provides differentiable grayscale erosion, dilation, opening, closing, gradient, top-hat, black-hat and geodesic
reconstruction on `(N, C, H, W)` tensors, plus learnable layers (`Erosion2d`, `Dilation2d`, `Opening2d`,
`Closing2d`) whose structuring element is trained by backpropagation. One prebuilt wheel runs on CUDA 12 and 13,
ROCm 10 and CPU, on Linux and Windows, for torch 2.13 and every later release. Flat structuring elements use the van
Herk-Gil-Werman algorithm, so the cost per pixel stays constant as the window grows.
"""
seo_links = {
    "GitHub": "https://github.com/vhrabar/serron",
    "PyPI": "https://pypi.org/project/serron/",
    "Changelog": "https://github.com/vhrabar/serron/blob/main/CHANGELOG.md",
}


def _escape_trailing_underscore(
    app: Sphinx, what: str, name: str, obj: object, options: dict[str, object], lines: list[str]
) -> None:
    # ``input_`` would otherwise be parsed as a reST hyperlink reference.
    for i, line in enumerate(lines):
        lines[i] = line.replace(":param input_:", r":param input\_:")


def setup(app: Sphinx) -> None:
    app.connect("autodoc-process-docstring", _escape_trailing_underscore)
