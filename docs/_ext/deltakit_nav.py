# (c) Copyright Riverlane 2025-2026. All rights reserved.
"""Sphinx extension that builds the sidebar shared by the Deltakit documentation sites.

The Deltakit documentation is split across several sites: the main Deltakit
site, and one site per package, such as this one. Every site shows the same
top-level entries in its sidebar, so readers move between the sites as if they
were one. The entries a site owns link to its own pages, and every other entry
links to the site that owns it.

A package site names the entry it owns in ``deltakit_nav_current``: that entry
links to the site's home page and expands into its whole table of contents. The
main site owns several entries, one per page, and maps them to their pages in
``deltakit_nav_pages``: each links to its page and expands into that page's own
sub-pages. A site leaves out entries it does not want with
``deltakit_nav_hidden``. The ``sidebar_deltakit_nav.html`` template renders the
sidebar. The entries are defined here rather than in each site's configuration,
so that this file can move unchanged into a package every Deltakit site
installs.
"""

from __future__ import annotations

import html
import os
from typing import TYPE_CHECKING, Any, NamedTuple

from docutils import nodes
from sphinx import addnodes
from sphinx.environment.adapters.toctree import TocTree
from sphinx.errors import ConfigError, ExtensionError

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.config import Config

DOCS_URL = "https://deltakit-docs.riverlane.com"
MAIN_SITE_URL = f"{DOCS_URL}/en/{{channel}}"


class NavEntry(NamedTuple):
    """A top-level entry of the shared sidebar.

    Attributes:
        key: The name a site uses in its configuration to own or hide this
            entry.
        title: The text the sidebar shows.
        url: The page the entry links to from the other sites. ``{channel}``
            stands for the documentation version to link to: see `_channel`.
    """

    key: str
    title: str
    url: str


NAV = (
    NavEntry("home", "Home", f"{MAIN_SITE_URL}/index.html"),
    NavEntry("setup", "Setup", f"{MAIN_SITE_URL}/setup.html"),
    NavEntry(
        "getting-started",
        "Getting Started",
        f"{MAIN_SITE_URL}/guide/getting_started.html",
    ),
    NavEntry("examples", "Examples", f"{MAIN_SITE_URL}/examples/index.html"),
    # Each package's site is a Read the Docs subproject of the main site,
    # served on its domain.
    NavEntry(
        "deltakit-compile",
        "deltakit-compile",
        f"{DOCS_URL}/projects/deltakit-compile/en/{{channel}}/index.html",
    ),
    NavEntry(
        "deltakit-visualise",
        "deltakit-visualise",
        f"{DOCS_URL}/projects/deltakit-visualise/en/{{channel}}/index.html",
    ),
    NavEntry("reference-api", "Reference API", f"{MAIN_SITE_URL}/api.html"),
    NavEntry(
        "contributing",
        "Contributing to Deltakit",
        f"{MAIN_SITE_URL}/CONTRIBUTING.html",
    ),
)


def _channel() -> str:
    """Return the version of the other sites to link to.

    Documentation built for a release links to the released documentation of
    the other sites. Everything else, including local builds and pull request
    previews, links to their latest documentation.

    Returns:
        ``"stable"`` for a release build, and ``"latest"`` otherwise.
    """
    if (
        os.environ.get("READTHEDOCS_VERSION") == "stable"
        or os.environ.get("READTHEDOCS_VERSION_TYPE") == "tag"
    ):
        return "stable"
    return "latest"


def _check_current(_app: Sphinx, config: Config) -> None:
    keys = [entry.key for entry in NAV]
    current = config.deltakit_nav_current
    if current is None and not config.deltakit_nav_pages:
        msg = "set deltakit_nav_current or deltakit_nav_pages to the entries you own"
        raise ConfigError(msg)
    if current is not None and current not in keys:
        msg = f"deltakit_nav_current must be one of {keys}, not {current!r}"
        raise ConfigError(msg)
    named = [*config.deltakit_nav_pages, *config.deltakit_nav_hidden]
    unknown = [key for key in named if key not in keys]
    if unknown:
        msg = (
            "deltakit_nav_pages and deltakit_nav_hidden must only name entries "
            f"in {keys}, not {unknown}"
        )
        raise ConfigError(msg)


def _page_item(
    app: Sphinx, pagename: str, context: dict[str, Any], entry: NavEntry, page: str
) -> str:
    """Render the sidebar item of an entry that links to one of this site's pages.

    The item is the page's entry in the root document's table of contents, with
    the page's own sub-pages under it. The root document has no entry there, so
    it gets a plain link.

    Args:
        app: The Sphinx application.
        pagename: The page being rendered, which decides the current entry.
        context: The template context of that page.
        entry: The sidebar entry to render.
        page: The document the entry links to.

    Returns:
        The HTML of the entry's list item.

    Raises:
        ExtensionError: If the page is not in the root document's table of
            contents.
    """
    root = app.config.root_doc
    if page == root:
        current = " current" if pagename == root else ""
        return (
            f'<li class="toctree-l1{current}"><a class="reference internal{current}" '
            f'href="{context["pathto"](root)}">{html.escape(entry.title)}</a></li>'
        )
    for toctree in app.env.get_doctree(root).findall(addnodes.toctree):
        if page not in toctree["includefiles"]:
            continue
        single = toctree.deepcopy()
        single["entries"] = [(entry.title, page)]
        single["includefiles"] = [page]
        resolved = TocTree(app.env).resolve(
            pagename, app.builder, single, titles_only=True, includehidden=True
        )
        item = resolved.next_node(nodes.list_item) if resolved else None
        if item is not None:
            return app.builder.render_partial(item)["fragment"]
    msg = f"deltakit_nav_pages: {page!r} is not in the table of contents of {root!r}"
    raise ExtensionError(msg)


def _add_nav(
    app: Sphinx,
    pagename: str,
    _templatename: str,
    context: dict[str, Any],
    _doctree: object,
) -> None:
    channel = _channel()
    entries = [
        entry._replace(url=entry.url.format(channel=channel))
        for entry in NAV
        if entry.key not in app.config.deltakit_nav_hidden
    ]
    context["deltakit_nav"] = entries
    context["deltakit_nav_current"] = app.config.deltakit_nav_current
    context["deltakit_nav_pages"] = {
        entry.key: _page_item(
            app, pagename, context, entry, app.config.deltakit_nav_pages[entry.key]
        )
        for entry in entries
        if entry.key in app.config.deltakit_nav_pages
    }


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the extension with Sphinx.

    Args:
        app: The Sphinx application.

    Returns:
        The extension's metadata.
    """
    app.add_config_value("deltakit_nav_current", None, "html", types=[str])
    app.add_config_value("deltakit_nav_pages", {}, "html", types=[dict])
    app.add_config_value("deltakit_nav_hidden", (), "html", types=[tuple, list])
    app.connect("config-inited", _check_current)
    app.connect("html-page-context", _add_nav)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
