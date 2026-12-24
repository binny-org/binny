"""Sphinx configuration for the Binny documentation."""

from pathlib import Path

from matplotlib.colors import to_hex

from binny.style import cmap, pastelize


HERE = Path(__file__).resolve().parent

BINNY_PURPLE = to_hex(cmap(0.00))
BINNY_VIOLET = to_hex(cmap(0.10))
BINNY_BLUE = to_hex(cmap(0.25))
BINNY_LIGHT_BLUE = to_hex(cmap(0.40))
BINNY_GREEN = to_hex(cmap(0.65))

BINNY_DARK_PURPLE = pastelize(BINNY_PURPLE, 0.25)
BINNY_DARK_VIOLET = pastelize(BINNY_VIOLET, 0.25)
BINNY_DARK_BLUE = pastelize(BINNY_BLUE, 0.25)
BINNY_DARK_LIGHT_BLUE = pastelize(BINNY_LIGHT_BLUE, 0.25)
BINNY_DARK_GREEN = pastelize(BINNY_GREEN, 0.25)

BINNY_THEME_COLORS = {
    "purple": (BINNY_PURPLE, BINNY_DARK_PURPLE),
    "violet": (BINNY_VIOLET, BINNY_DARK_VIOLET),
    "blue": (BINNY_BLUE, BINNY_DARK_BLUE),
    "light-blue": (BINNY_LIGHT_BLUE, BINNY_DARK_LIGHT_BLUE),
    "green": (BINNY_GREEN, BINNY_DARK_GREEN),
}


def write_binny_palette_css(app, exception):
    """Generate the documentation CSS palette from Binny colors."""
    if exception is not None or app.builder.format != "html":
        return
    css = ":root {\n"
    css += "  color-scheme: light dark;\n"
    css += '\n'.join(
        f"  --binny-{name}: light-dark({', '.join(color)});"
        for name, color in BINNY_THEME_COLORS.items()
    )
    css += "\n}\n"
    css += (
        "[data-theme='light'] {\n"
        "  color-scheme: light;\n"
        "}\n"
        "[data-theme='dark'] {\n"
        "  color-scheme: dark;\n"
        "}\n"
    )


    output = Path(app.outdir) / "_static" / "binny-palette.css"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(css, encoding="utf-8")


def setup(app):
    """Register the generated Binny palette."""
    app.connect("build-finished", write_binny_palette_css)


# -----------------------------------------------------------------------------
# Project information
# -----------------------------------------------------------------------------
project = "Binny"
copyright = "2026, Nikolina Šarčević, Matthijs van der Wild, Rebekah Polen"
author = "Nikolina Šarčević, Matthijs van der Wild, Rebekah Polen"

# -----------------------------------------------------------------------------
# General configuration
# -----------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.githubpages",
    "sphinx.ext.doctest",
    "sphinx_design",
    "sphinx_multiversion",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
    "matplotlib.sphinxext.plot_directive",
]

# Bibliography settings.
bibtex_bibfiles = ["references.bib"]
from pybtex.plugin import register_plugin
from pybtex.style.formatting.plain import Style
from pybtex.style.template import join, node, sentence


@node
def abbreviated_names(children, context, role):
    """Format abbreviated author lists using et al."""
    authors = context["entry"].persons[role]
    style = context["style"]

    return join(sep="")[
        style.format_name(authors[0], style.abbreviate_names),
        " et al.",
    ].format_data(context)


class BinnyBibliographyStyle(Style):
    """Bibliography style with concise author lists."""

    def format_names(self, role, as_sentence=True):
        from pybtex.style.template import names

        @node
        def formatted_names(children, context):
            authors = context["entry"].persons[role]

            if len(authors) > 2 or (
                len(authors) == 2
                and str(authors[-1]) == "others"
            ):
                return abbreviated_names(role).format_data(context)

            return names(
                role, sep=", ", sep2=" and ", last_sep=", and "
            ).format_data(context)

        result = formatted_names()

        return sentence[result] if as_sentence else result


register_plugin(
    "pybtex.style.formatting",
    "binny",
    BinnyBibliographyStyle,
)

bibtex_default_style = "binny"
bibtex_reference_style = "author_year"

# Plot output settings.
plot_formats = [("png", 300)]
plot_html_show_source_link = False
plot_html_show_formats = False

plot_pre_code = """
import matplotlib
matplotlib.use("Agg")
"""

# General plot settings
plot_rcparams = {
    # tick style
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    # global font sizes
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 17,
    "legend.fontsize": 15,
    # tick label sizes
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    # nice defaults
    "axes.linewidth": 2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
}

autoclass_content = "both"

autodoc_default_options = {
    "members": True,
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "binny.core.rst"]

# -----------------------------------------------------------------------------
# Doctest configuration
# -----------------------------------------------------------------------------
doctest_global_setup = r"""
import numpy as np
np.set_printoptions(precision=12, suppress=True)
"""

# -----------------------------------------------------------------------------
# Copybutton configuration
# -----------------------------------------------------------------------------
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True
copybutton_copy_empty_lines = False

# -----------------------------------------------------------------------------
# Sidebar layout
# -----------------------------------------------------------------------------
html_sidebar = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/variant-selector.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
    ],
}

# -----------------------------------------------------------------------------
# Sphinx Multiversion
# -----------------------------------------------------------------------------
# smv_tag_whitelist = r"^v\d+\.\d+\.\d+$"
# smv_branch_whitelist = "main"

smv_tag_whitelist = r"^$"
smv_branch_whitelist = r"^main$"

# -----------------------------------------------------------------------------
# HTML output
# -----------------------------------------------------------------------------
html_theme = "furo"
html_favicon = "_static/assets/favicon.png"
html_permalinks_icon = "<span>#</span>"

if html_theme == "furo":
    html_theme_options = {
        "source_repository": "https://github.com/binny-org/binny/",
        "source_branch": "main",
        "source_directory": "docs/",
        "light_logo": "assets/logo.png",
        "dark_logo": "assets/logo.png",
        "footer_icons": [
            {
                "name": "GitHub",
                "url": "https://github.com/binny-org/binny",
                "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0"
                     viewBox="0 0 16 16">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                    0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                    -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87
                    2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
                    0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21
                    2.2.82A7.65 7.65 0 0 1 8 3.87c.68 0 1.36.09 2 .26
                    1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12
                    .51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65
                    3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01
                    2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16
                    8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
                "class": "",
            },
        ],
        "light_css_variables": {
            "color-brand-primary": BINNY_PURPLE,
            "color-brand-content": BINNY_BLUE,
            "color-link": BINNY_BLUE,
            "color-link--hover": BINNY_VIOLET,
            "color-link--visited": BINNY_PURPLE,
        },
        "dark_css_variables": {
            "color-brand-primary": BINNY_DARK_GREEN,
            "color-brand-content": BINNY_DARK_BLUE,
            "color-link": BINNY_DARK_BLUE,
            "color-link--hover": BINNY_DARK_GREEN,
            "color-link--visited": BINNY_DARK_BLUE,
        },
    }

html_static_path = ["_static"]

html_css_files = [
    "binny-palette.css",
    "binny.css",
]
