import taichi as ti
import checkpointing

ITERATIONS = 1000
LEARNING_ITERATIONS = 100
CHECKPOINTS = 20
LEARNING_RATE = 1e-2
SEED = 1
INT_MAX = 2147483647

ti.init(arch=ti.cpu, random_seed=SEED)
scalar = lambda: ti.field(dtype=ti.f64)
scalar_int = lambda: ti.field(dtype=ti.i32)

checkpointer = checkpointing.dynamic_checkpoint(CHECKPOINTS)

dt = 1e-3
target = 3
a_initial = 5

def reset_vars():
    global x, v, a, loss
    x = scalar()
    v = scalar()
    a = scalar()
    loss = scalar()
    
@ti.kernel
def step_fwd(i: int, global_step: int):
    v[i] += v[i - 1] + a[None] * dt
    x[i] += x[i - 1] + v[i] * dt
    
@ti.kernel
def random_thing_fwd(i: int, global_step: int):
    x[i] += 0.5 * a[None] * dt * dt
    
@ti.kernel
def step_bkwd(i: int, global_step: int):
    v[i] += v[i - 1] + a[None] * dt
    x[i] += x[i - 1] + v[i] * dt
    
@ti.kernel
def random_thing_bkwd(i: int, global_step: int):
    x[i] += 0.5 * a[None] * dt * dt
    
@ti.kernel
def calc_loss():
    diff = target - x[1]
    loss[None] += diff * diff
    
def end_cond() -> bool:
    return checkpointer.global_iteration >= ITERATIONS + 1
    
def initialize_ng():
    loss[None] = 0
    a[None] = 5
    
def registers():
    reset_vars()
    checkpointer.register_initial(0, (), a, scalar)
    checkpointer.register_loss(loss)
    registers_evolve()
    
def reset_evolves():
    global x, v
    x = scalar()
    v = scalar()
    
def registers_evolve():
    reset_evolves()
    checkpointer.register_evolving(0, (), x, scalar)
    checkpointer.register_evolving(0, (), v, scalar)
    
if __name__ == '__main__':
    
    checkpointer.add_initialize_no_grad(initialize_ng)
    checkpointer.add_loss_func(calc_loss)
    checkpointer.add_step(step_fwd)
    checkpointer.add_step(random_thing_fwd)
    checkpointer.add_step_copy(step_bkwd)
    checkpointer.add_step_copy(random_thing_bkwd)
    checkpointer.add_evolve_reset_func(registers_evolve)
    
    for l in range(LEARNING_ITERATIONS):
        registers()
        checkpointer.train_iter(end_cond)
        
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}')
            print(f'loss={loss[None]}')
        
        a[None] -= a.grad[None] * LEARNING_RATE
        checkpointer.save_inits()