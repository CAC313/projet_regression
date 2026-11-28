import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "gd_regression"
author = "Cheikh Atab COLY"
release = "0.1.0"
language = "fr"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

autodoc_member_order = "bysource"
html_theme = "alabaster"
