# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------
from __future__ import annotations

import sys
from pathlib import Path

import deltakit

# Make the local extensions in `_ext` importable.
sys.path.insert(0, str(Path(__file__).parent / "_ext"))

# -- Project information -----------------------------------------------------

project = "Deltakit"
version = deltakit.__version__
copyright = "2020-2025, Riverlane"  # noqa: A001
author = "Riverlane Ltd and contributors"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "myst_nb",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.autosummary",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx_design",
    # Builds the sidebar shared by the Deltakit documentation sites:
    # see `_ext/deltakit_nav.py`.
    "deltakit_nav",
    # Resolves links to `.ipynb` files to the notebook pages built from
    # Markdown: see `_ext/notebook_links.py`.
    "notebook_links",
]
myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "amsmath",
    "substitution",
]
# Generate GitHub-style anchors for headings, so `[text](#some-heading)` links
# resolve both on GitHub and in the built docs.
myst_heading_anchors = 3

nb_execution_mode = "force"
nb_execution_excludepatterns = [
    "**/*.ipynb",
]
nb_execution_cache_path = ".jupyter_cache"
# Seconds a single cell may run. The slowest cell, in `guide/error_budgeting.md`,
# took 449 s on a laptop in December 2026.
nb_execution_timeout = 900

autosectionlabel_prefix_document = True
autosummary_generate = True
autosummary_generate_overwrite = True  # Sphinx ≥ 7.2

templates_path = ["_templates"]
# include class docstring + __init__ docstring (shows Parameters)
autoclass_content = "both"
numpydoc_show_class_members = False
autodoc_member_order = "bysource"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "Thumbs.db",
    ".DS_Store",
    "json/*",
    "_build/jupyter_execute",
    "_build/html",
    "examples/notebooks/demo",
    "examples/notebooks/template_notebook.md",
    "examples/notebooks/qmem/rotated_planar_quantum_memory_plots.md",
    # The guides of the deltakit-compile and deltakit-visualise packages are
    # published on their own sites, which the sidebar links to. These copies
    # are not built here.
    "deltakit_compile",
    "deltakit_visualise",
]

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# Title for name link at the top of the documentation home page.
html_title = f"{project} v{version}"

# Favicon setup:
# https://www.sphinx-doc.org/en/master/usage/configuration.html#confval-html_favicon
html_favicon = "logo/deltakit_favicon.png"

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_permalinks_icon = "<span>#</span>"
html_theme = "sphinxawesome_theme"

# Paths that contain custom static files (such as style sheets), relative to this
# directory. They are copied after the theme's static files.
html_static_path = ["_static"]

# Show the sidebar shared by the Deltakit documentation sites in place of the
# theme's table of contents. This site owns the entries for its own pages, each
# of which links to the page and expands into its sub-pages. The API reference
# is linked from the other sites and the home page, not from this sidebar.
html_sidebars = {"**": ["sidebar_main_nav_links.html", "sidebar_deltakit_nav.html"]}
deltakit_nav_pages = {
    "home": "index",
    "setup": "setup",
    "getting-started": "guide/getting_started",
    "examples": "examples/index",
    "contributing": "CONTRIBUTING",
}
deltakit_nav_hidden = ("reference-api",)

# Custom style sheets, relative to the paths in `html_static_path`.
html_css_files = ["css/custom.css"]

# no link to an *.rst source
html_show_sourcelink = False

# Theme options are theme-specific and customise the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation at https://www.sphinx-doc.org/en/master/usage/theming.html.
html_theme_options = {
    "logo_light": "logo/deltakit_favicon.png",
    "logo_dark": "logo/deltakit_favicon.png",
}

# Configure MathJax v3
mathjax3_config = {
    "tex": {
        "packages": {"[+]": ["physics"]}  # Add the physics package
    },
    "loader": {
        "load": ["[tex]/physics"]  # Load physics extension
    },
}

highlight_language = "python3"

suppress_warnings = [
    "autosummary.import_cycle",
]

linkcheck_timeout = 360
linkcheck_retries = 2

# `npmjs.com` sits behind bot protection that answers non-browser clients with
# HTTP 403, so `linkcheck` reports these URLs as broken from CI runners even
# though they resolve fine in a browser.
linkcheck_ignore = [
    r"https://www\.npmjs\.com/.*",
    # Hosts that answer a normal request but stall or refuse for the CI runners.
    # Raising linkcheck_timeout does not help there. It only makes the job wait
    # longer before failing on something that says nothing about the documentation.
    # Both were checked by hand on 2026-08-04 and answered 200 in under a second.
    #
    # Read timed out at the full linkcheck_timeout in runs 30798353783 and
    # 30752780915. Unreachable in 30797197824.
    r"https://learn\.scientific-python\.org/",
    # Answers 403 to requests that do not look like a browser, seen in run
    # 30797197824.
    r"https://www\.twilio\.com/",
]
