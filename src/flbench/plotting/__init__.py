"""
Tools to create all plots across the project.
"""

from __future__ import annotations

__all__ = [
    "style",
]

import matplotlib.pyplot as plt
import mplhep

style = mplhep.style.CMS  # habits ...
plt.style.use(style)
