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
    ti.root.dense(ti.i, ITERATIONS + 1).place(x)
    ti.root.dense(ti.i, ITERATIONS + 1).place(x.grad) 
    ti.root.dense(ti.i, ITERATIONS + 1).place(v)
    ti.root.dense(ti.i, ITERATIONS + 1).place(v.grad)
    
    ti.root.place(a)
    ti.root.place(a.grad)
    ti.root.place(loss)
    ti.root.place(loss.grad)
    
    a[None] = 5
    loss[None] = 0
    
@ti.kernel
def reset():
    loss[None] = 0
    loss.grad[None] = 0
    a.grad[None] = 0
    for i in range(ITERATIONS + 1):
        x[i] = 0
        x.grad[i] = 0
        v[i] = 0
        v.grad[i] = 0
        
@ti.kernel
def step(iter: int):
    v[iter] += v[iter - 1] + a[None] * dt
    x[iter] += x[iter - 1] + v[iter] * dt 

@ti.kernel
def random_thing(iter: int):
    x[iter] += 0.5 * a[None] * dt * dt

@ti.kernel
def calc_loss():
    diff = target - x[ITERATIONS]
    loss[None] += diff * diff
    
if __name__ == "__main__":
    allocate()
    for l in range(LEARNING_ITERATIONS):
        with ti.ad.Tape(loss=loss):
            for s in range(1, ITERATIONS + 1):
                step(s)
                random_thing(s)
            calc_loss()
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}, (final x={x[ITERATIONS]})')
            print(f'loss={loss[None]}')
        a[None] -= a.grad[None] * LEARNING_RATE
        reset()