import numpy as np

def priority_v2(item, bins_remain_cap):
    priority = np.exp([item / (cap + 1) for cap in bins_remain_cap])
    return priority
