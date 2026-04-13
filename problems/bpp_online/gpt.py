def priority_v2(item, bins_remain_cap):
    priority = []
    for cap in bins_remain_cap:
        if cap >= item:
            priority.append(item / (cap + 1))
        else:
            priority.append(float('-inf'))
    return priority
