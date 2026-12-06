import numpy as np
from gate_env import GateEnv, MAX_STEPS
from expert import Expert
env=GateEnv(render=False); ex=Expert(env); ex.shuttle_clear=lambda h: True
from collections import Counter
c=Counter(); steps=[]
for seed in range(40):
    env.reset(seed); ex.reset()
    for k in range(MAX_STEPS):
        env.step(ex.act())
        if env.collided or ex.PHASES[ex.phase]=="done": break
    c[env.grade()[1]]+=1
print("no-wait expert:", dict(c))
