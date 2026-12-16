"""Groupwise ranking: independent objectives, tied targets, no PPA in prompts."""
import math
OBJECTIVES = {'area_um2':-1, 'power_mW':-1, 'design_setup_slack_ns':1}


def tiers(values, direction=1, absolute=0., relative=0.):
    if not values or not all(math.isfinite(v) for v in [*values,absolute,relative]) or min(absolute,relative)<0:
        raise ValueError('Invalid ranking values/tolerances')
    order=sorted(range(len(values)),key=lambda i:(-direction*values[i],i));groups=[]
    for i in order:
        if not groups:
            groups.append([i]);continue
        # Complete-link tiers: each member must be within tolerance of every peer.
        if all(abs(values[i]-values[j])<=max(absolute,relative*max(abs(values[i]),abs(values[j]))) for j in groups[-1]):groups[-1].append(i)
        else:groups.append([i])
    return groups


def tier_ranks(groups, n):
    if sorted(i for g in groups for i in g)!=list(range(n)) or any(not g for g in groups):raise ValueError('Ranking must contain every variant exactly once')
    ranks=[0.]*n;position=0
    for g in groups:
        rank=position+(len(g)-1)/2
        for i in g:ranks[i]=rank
        position+=len(g)
    return ranks
