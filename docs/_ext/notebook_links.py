# (c) Copyright Riverlane 2026. All rights reserved.
"""Sphinx extension that resolves links to ``.ipynb`` files to notebook pages.

The notebooks are stored as MyST Markdown, but readers download them, and open
them in Jupyter, as ``.ipynb`` files. Links between notebooks therefore name the
``.ipynb`` file, so that they also work between downloaded notebooks. No such
file exists in the documentation sources, so MyST cannot resolve the link on its
own: this extension points it at the page built from the Markdown notebook.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform

if TYPE_CHECKING:
    from sphinx.application import Sphinx


class NotebookLinks(SphinxPostTransform):
    """Turn MyST links to ``<notebook>.ipynb`` into links to that notebook's page.

    Attributes:
        default_priority: Runs the transform before MyST resolves its
            references, at priority 9.
    """

    default_priority = 8

    def run(self, **_kwargs: Any) -> None:
        for node in self.document.findall(addnodes.pending_xref):
            if node["reftype"] != "myst" or node["refdomain"]:
                continue
            path, _, anchor = node["reftarget"].partition("#")
            if not path.endswith(".ipynb"):
                continue
            refdoc = node.get("refdoc", self.env.docname)
            srcdir = Path(self.env.srcdir).resolve()
            notebook = ((srcdir / refdoc).parent / path).resolve()
            if not notebook.is_relative_to(srcdir):
                continue
            docname = notebook.relative_to(srcdir).with_suffix("").as_posix()
            if docname in self.env.found_docs:
                node["refdomain"] = "doc"
                node["reftarget"] = docname
                node["reftargetid"] = anchor or None


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the extension with Sphinx.

    Args:
        app: The Sphinx application.

    Returns:
        The extension's metadata.
    """
    app.add_post_transform(NotebookLinks)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
