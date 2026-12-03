import numpy as np


def window(ds, t_K):
    lo = t_K.min()
    return ds[lo:t_K.max() + 1][t_K - lo]


from src.data.robomme import action_stats, build_datasets
