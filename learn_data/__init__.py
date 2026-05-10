# SPDX-FileCopyrightText: 2026 Dan J. Bower <dbower@eaps.ethz.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.resources
from importlib.abc import Traversable

DATA: Traversable = importlib.resources.files(f"{__package__}.data")

from learn_data.regression import DataScaler
