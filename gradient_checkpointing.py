import taichi as ti

#TODO:MATCH ALGORITHM LIKE ON PAPER

ITERATIONS = 1000
CHECKPOINTS = 20
assert ITERATIONS % CHECKPOINTS == 0, 'SUBDIVISIONS SHOULD NOT BE A DECIMAL'
SUB_ITERATIONS = int(ITERATIONS / CHECKPOINTS)
LEARNING_ITERATIONS = 1000
LEARNING_RATE = 1e-2
SEED = 1


ti.init(arch=ti.cpu, random_seed=SEED)
scalar = lambda: ti.field(dtype=ti.f64)

dt = 1e-3
target = 3
x = scalar()
v = scalar()
a = scalar()
loss = scalar()

checkpoints = {
    'x': scalar(),
    'v': scalar()
}

def allocate():
    ti.root.dense(ti.i, SUB_ITERATIONS + 1).place(x, x.grad, v, v.grad)
    
    ti.root.place(loss)
    ti.root.place(loss.grad)
    ti.root.place(a)
    ti.root.place(a.grad)
    
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints['x'])
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints['x'].grad)
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints['v'])
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints['v'].grad)
    
    loss[None] = 0.0
    a[None] = 5.0
    
@ti.kernel
def load_state(s: int):
    x[0] = checkpoints['x'][s]
    v[0] = checkpoints['v'][s]
    
@ti.kernel
def save_state(s: int):
    checkpoints['x'][s] = x[SUB_ITERATIONS]
    checkpoints['v'][s] = v[SUB_ITERATIONS]
    
@ti.kernel
def load_grad(s: int):
    x.grad[SUB_ITERATIONS] = checkpoints['x'].grad[s]
    v.grad[SUB_ITERATIONS] = checkpoints['v'].grad[s]
    
@ti.kernel
def save_grad(s: int):
    checkpoints['x'].grad[s] = x.grad[0]
    checkpoints['v'].grad[s] = v.grad[0]
    
@ti.kernel
def save_last_grads():
    checkpoints['x'].grad[CHECKPOINTS] = x.grad[SUB_ITERATIONS]
    checkpoints['v'].grad[CHECKPOINTS] = v.grad[SUB_ITERATIONS]

@ti.kernel    
def reset_sim():
    for i in range(SUB_ITERATIONS + 1):
        x[i] = 0
        v[i] = 0

@ti.kernel
def reset_grads():
    for i in range(SUB_ITERATIONS + 1):
        x.grad[i] = 0
        v.grad[i] = 0
  
@ti.kernel
def reset():
    loss[None] = 0
    loss.grad[None] = 0
    a.grad[None] = 0
    
    for i in range(SUB_ITERATIONS + 1):
        x[i] = 0
        x.grad[i] = 0
        v[i] = 0
        v.grad[i] = 0
    
    for i in range(CHECKPOINTS + 1):
        checkpoints['x'][i] = 0
        checkpoints['x'].grad[i] = 0
        checkpoints['v'][i] = 0
        checkpoints['v'].grad[i] = 0

@ti.kernel
def step(iter: int):
    v[iter] += v[iter - 1] + a[None] * dt
    x[iter] += x[iter - 1] + v[iter] * dt 

@ti.kernel
def random_thing(iter: int):
    x[iter] += 0.5 * a[None] * dt * dt
    
@ti.ad.grad_replaced
def substep(s: int):
    reset_sim()
    load_state(s)
    
    for times in range(1, SUB_ITERATIONS + 1):
        step(times)
        random_thing(times)
        
    save_state(s + 1)

@ti.ad.grad_for(substep)
def substep_grad(s: int):
    reset_sim()
    load_state(s)
    
    for times in range(1, SUB_ITERATIONS + 1):
        step(times)
        random_thing(times)
    
    # if(s != CHECKPOINTS - 1):
    load_grad(s + 1)
        
    for times in range(SUB_ITERATIONS, 0, -1):
        random_thing.grad(times)
        step.grad(times)
    
    save_grad(s)
    reset_grads()
    
@ti.kernel
def calc_loss():
    diff = target - x[SUB_ITERATIONS]
    loss[None] += diff * diff
    
if __name__ == '__main__':
    allocate()
    for l in range(LEARNING_ITERATIONS):
        for s in range(CHECKPOINTS):
                substep(s)
        with ti.ad.Tape(loss=loss):
            calc_loss()
        save_last_grads()
        for s in range(CHECKPOINTS - 1, -1, -1):
            substep.grad(s)
            
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}')
            print(f'loss={loss[None]}')
        a[None] -= a.grad[None] * LEARNING_RATE
        reset()