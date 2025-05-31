import taichi as ti

ITERATIONS = 1000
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

def allocate():
    ti.root.place(x)
    ti.root.place(x.grad) 
    ti.root.place(v)
    ti.root.place(v.grad)
    
    ti.root.place(a)
    ti.root.place(a.grad)
    ti.root.place(loss)
    ti.root.place(loss.grad)
    
    loss[None] = 0
    x[None] = 0
    v[None] = 0
    a[None] = 5
    
@ti.kernel
def step():
    v[None] += a[None] * dt
    x[None] += v[None] * dt 

@ti.kernel
def random_thing():
    x[None] += 0.5 * a[None] * dt * dt
    
@ti.ad.grad_replaced
def substep():
    step()
    random_thing()
    
@ti.kernel
def calc_prev_state():
    x[None] -= v[None] * dt + 0.5 * a[None] * dt * dt
    v[None] -= a[None] * dt

@ti.ad.grad_for(substep)
def substep_grad():
    calc_prev_state()
    
    random_thing.grad()
    step.grad()
    
@ti.kernel
def calc_loss():
    diff = target - x[None]
    loss[None] += diff * diff

@ti.kernel
def reset():
    loss[None] = 0
    loss.grad[None] = 0
    a.grad[None] = 0
    
    x[None] = 0
    x.grad[None] = 0
    v[None] = 0
    v.grad[None] = 0
    

if __name__ == '__main__':
    allocate()
    for l in range(LEARNING_ITERATIONS):
        with ti.ad.Tape(loss=loss):
            for s in range(ITERATIONS):
                substep()
            calc_loss()
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}')
            print(f'loss={loss[None]}')
        a[None] -= a.grad[None] * LEARNING_RATE
        reset()

# v += a * dt
# x += v * dt + 0.5 * a * dt * dt

# x -= v * dt + 0.5 * dt * dt
# v -= a * dt