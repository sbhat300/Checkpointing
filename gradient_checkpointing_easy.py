import taichi as ti
import checkpointing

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

def initial_conditions():
    loss[None] = 0.0
    a[None] = 5.0

@ti.kernel
def step(iter: int, global_step: int):
    v[iter] += v[iter - 1] + a[None] * dt
    x[iter] += x[iter - 1] + v[iter] * dt 

@ti.kernel
def random_thing(iter: int, global_step: int):
    x[iter] += 0.5 * a[None] * dt * dt
    
@ti.kernel
def calc_loss():
    diff = target - x[SUB_ITERATIONS]
    loss[None] += diff * diff
    
if __name__ == '__main__':
    #setup checkpointer
    checkpointer = checkpointing.gradient_checkpoint(ITERATIONS, CHECKPOINTS)
    checkpointer.register_initial(0, (), a)
    checkpointer.register_loss(loss)
    checkpointer.register_evolving(0, (), x, scalar)
    checkpointer.register_evolving(0, (), v, scalar)
    checkpointer.allocate()
    checkpointer.add_loss_func(calc_loss)
    checkpointer.add_step(step)
    checkpointer.add_step(random_thing)
    
    initial_conditions()
    checkpointer.copy_initials()
    
    for l in range(LEARNING_ITERATIONS):
        checkpointer.train_iter()
            
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}')
            print(f'loss={loss[None]}')
        a[None] -= a.grad[None] * LEARNING_RATE