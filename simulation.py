import taichi as ti

ITERATIONS = 1000
LEARNING_ITERATIONS = 10
LEARNING_RATE = 1e-2
SEED = 1

ti.init(arch=ti.cpu, random_seed=SEED)
scalar = lambda: ti.field(dtype=ti.f64)

dt = 1e-3
target = 3
x = scalar()
v = scalar()
a = scalar()

def allocate():
    ti.root.dense(ti.i, ITERATIONS + 1).place(x)
    ti.root.dense(ti.i, ITERATIONS + 1).place(v)
    
    ti.root.place(a)
    
    a[None] = 5

@ti.kernel
def step(iter: int):
    v[iter] += v[iter - 1] + a[None] * dt
    x[iter] += x[iter - 1] + v[iter] * dt 

@ti.kernel
def random_thing(iter: int):
    x[iter] += 0.5 * a[None] * dt * dt

    
if __name__ == "__main__":
    allocate()
    for s in range(1, ITERATIONS + 1):
        step(s)
        random_thing(s)
    print(f'FINAL X: {x[ITERATIONS]}') 