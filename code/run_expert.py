import sys, numpy as np, time
from gate_env import GateEnv, MAX_STEPS
from expert import Expert
env=GateEnv(render=False); ex=Expert(env)
res=[]
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    env.reset(seed); ex.reset(); t=time.time(); log=[]
    for k in range(MAX_STEPS):
        a=ex.act(); env.step(a); log.append(ex.phase)
        if env.collided or ex.PHASES[ex.phase]=="done": break
    ok,why=env.grade()
    ph=[ex.PHASES[i] for i in sorted(set(log))]
    res.append(ok)
    print(seed, ok, why, getattr(env,"hit_geom",""), "gx %.3f"%env.gate_x(env.t), "steps",k+1, "last phase", ex.PHASES[ex.phase], "gap %.1f"%env.gap_mm(), "tcp", np.round(env.tcp(),3), "can", np.round(env.can_pose()[0],3), "%.1fs"%(time.time()-t))
print("success", np.mean(res))
