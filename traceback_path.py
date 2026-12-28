"""Recover one optimal anchored path for display. Coordinates are one-based."""
import numpy as np
from run import GAP
def trace(sim,D,R):
    pair=sim[:D-1,R-1:]
    m,n=pair.shape
    dp=np.zeros((m+1,n+1))
    jumps=np.zeros((m,n),int)
    for i in reversed(range(m)):
        for j in reversed(range(n)):
            scores=[0.,pair[i,j]+dp[i+1,j+1],dp[i,j+1]-GAP,dp[i+1,j]-GAP]
            if i==j==0:scores=scores[:2]
            jumps[i,j]=np.argmax(scores)
            dp[i,j]=max(scores)
    i=j=0
    path=[]
    while i<m and j<n and jumps[i,j]:
        move=jumps[i,j]
        path.append((i+1,j+R,['','pair','skip_R','skip_E'][move],pair[i,j] if move==1 else -GAP,dp[i,j]))
        i+=move!=2
        j+=move!=3
    score=dp[0,0]*2/(m+n)
    return path,score
