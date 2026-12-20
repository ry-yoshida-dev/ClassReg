import numpy as np
from numpy.typing import NDArray

class StandardScaler:
    with_mean: bool
    with_std: bool
    mean_: NDArray[np.floating]

    def __init__(self, *, with_mean: bool = True, with_std: bool = True) -> None: ...

class MinMaxScaler:
    data_min_: NDArray[np.floating]

    def __init__(self) -> None: ...

class RobustScaler:
    def __init__(self) -> None: ...

class FunctionTransformer:
    def __init__(self) -> None: ...
