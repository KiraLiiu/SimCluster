# dp.py
import argparse
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KDTree, KernelDensity, NearestNeighbors

def avg_shortest_dist(X, N_samples):

    N = len(X)
    kdt = KDTree(X, metric='euclidean')

    list_d = []
    for i in range(N_samples):
        i1 = np.random.choice(N,replace=False,size=1)
        x1 = X[i1,:]
        d = kdt.query(x1, k=2, return_distance=True)[0][0][1]
        list_d += [d]
    return np.mean(list_d)

def dp_nn(X, bw=0.1, eff=10000):
    kde = KernelDensity(kernel='gaussian', bandwidth=bw).fit(X.values)
    rho = np.exp(kde.score_samples(X.values))
    sort_rho_idx = np.argsort(-np.array(rho))
    
    delta = np.full(X.shape[0], np.inf)
    nneigh = np.full(X.shape[0], -1, dtype=int)

    # Prepare NearestNeighbors search (note: fitting is delayed to use partial data)
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
    
    if eff:
        th = min(X.shape[0], eff)
    else:
        th = X.shape[0]
    for i in range(1, th):  # Skip the highest density point
        # Fit NN on points with higher density than the current point
        higher_density_points = X.iloc[sort_rho_idx[:i]]
        nn.fit(higher_density_points)
        
        # Find the nearest neighbor with higher density for the current point
        current_point = X.iloc[[sort_rho_idx[i]]]
        distance, index = nn.kneighbors(current_point)
        
        # Update delta and nneigh for the current point
        delta[sort_rho_idx[i]] = distance[0][0]
        # Map local index back to the global index
        nneigh[sort_rho_idx[i]] = sort_rho_idx[:i][index[0][0]]

    # The highest density point gets the maximum delta among others
    delta[sort_rho_idx[0]] = np.max(delta[sort_rho_idx[1:th]])

    # Construct the output DataFrame
    df = X.copy()
    df['rho'] = rho
    df['delta'] = delta
    df['nneigh'] = nneigh
    df['ordrho'] = sort_rho_idx
    df['rd'] = df['rho'] * df['delta']
    df['rd_rank'] = df['rd'].rank(ascending=False)
    
    return df

def dp_pdist(X, bw=0.1):   
    distance_matrix = pdist(X, metric='euclidean')
    distance_matrix = squareform(distance_matrix)
    
    kde = KernelDensity(kernel='gaussian', bandwidth=bw).fit(X.values)
    rho = np.exp(kde.score_samples(X.values))
    sort_rho_idx = np.argsort(-np.array(rho))
    
    delta, nneigh = [float(distance_matrix.max())] * X.shape[0], [0] * X.shape[0] 
    delta[sort_rho_idx[0]] = -1.
    for i in range(X.shape[0]):
        for j in range(0, i):
            old_i, old_j = sort_rho_idx[i], sort_rho_idx[j]
            if distance_matrix[old_i, old_j] < delta[old_i]:
                delta[old_i] = distance_matrix[old_i, old_j]
                nneigh[old_i] = old_j
    delta[sort_rho_idx[0]] = max(delta)
    
    df = X.copy(deep=True)
    df['rho'] = rho
    df['delta'] = delta
    df['nneigh'] = nneigh
    df['ordrho'] = sort_rho_idx
    df['rd'] = df['rho'] * df['delta']
    df['rd_rank'] = df.rd.rank(ascending=False)

    return df

def dp(X, bw=0.1, mode='pdist', eff=10000):
    if mode == 'pdist':
        return dp_pdist(X, bw)
    elif mode == 'nn':
        return dp_nn(X, bw, eff)
    else:
        raise ValueError(f"Unknown mode: {mode}")

