"""``DataFrame.guard`` accessor, registered on import of :mod:`mergeguard`."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._audit import audit_merge, safe_merge
from ._report import MergeReport


@pd.api.extensions.register_dataframe_accessor("guard")
class GuardAccessor:
    """Merge auditing from a DataFrame.

    Examples
    --------
    >>> import mergeguard  # registers the accessor
    >>> orders.guard.audit(customers, on="customer_id", how="left")  # doctest: +SKIP
    >>> orders.guard.merge(customers, on="customer_id", how="left",
    ...                    validate="m:1")  # doctest: +SKIP
    """

    def __init__(self, df: pd.DataFrame):
        self._df = df

    def audit(self, right: pd.DataFrame, **kwargs: Any) -> MergeReport:
        """Same as :func:`mergeguard.audit_merge` with this frame as ``left``."""
        return audit_merge(self._df, right, **kwargs)

    def merge(self, right: pd.DataFrame, **kwargs: Any) -> Any:
        """Same as :func:`mergeguard.safe_merge` with this frame as ``left``."""
        return safe_merge(self._df, right, **kwargs)
