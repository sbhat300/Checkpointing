import taichi as ti
import checkpointing

real = ti.f64
ti.init(default_fp=real, flatten_if=True)

vis_interval = 64
steps = 2000
CHECKPOINTS = 100
LEARNING_ITERATIONS = 200

checkpointer = checkpointing.dynamic_checkpoint(CHECKPOINTS)

scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(2, dtype=real)

billiard_layers = 4
n_balls = 1 + (1 + billiard_layers) * billiard_layers // 2
target_ball = n_balls - 1

goal = [0.9, 0.75]
radius = 0.03
elasticity = 0.8

dt = 0.003
alpha = 0.00000
learning_rate = 0.01

init_x_copy = [0.1, 0.5]
init_v_copy = [0.3, 0.0]

def reset_evolving():
    global x, x_inc, v, impulse
    x = vec()
    x_inc = vec()
    v = vec()
    impulse = vec()

def registers_evolve():
    reset_evolving()
    checkpointer.register_evolving(1, (n_balls,), x, vec)
    checkpointer.register_evolving(1, (n_balls,), x_inc, vec)
    checkpointer.register_evolving(1, (n_balls,), v, vec)
    checkpointer.register_evolving(1, (n_balls,), impulse, vec)

def reset_vars():
    global loss, init_x, init_v
    loss = scalar()
    init_x = vec()
    init_v = vec()

def registers():
    reset_vars()
    checkpointer.register_loss(loss)
    checkpointer.register_initial(0, (), init_x, vec)
    checkpointer.register_initial(0, (), init_v, vec)
    registers_evolve()
    
def copy_vals():
    for i in range(2):
        init_x_copy[i] = init_x[None][i]
        init_v_copy[i] = init_v[None][i]
        
def load_vals():
    for i in range(2):
        init_x[None][i] = init_x_copy[i]
        init_v[None][i] = init_v_copy[i]
        
def end_cond() -> bool:
    return checkpointer.global_iteration >= steps + 1

@ti.kernel
def initialize():
    x[0, 0] = init_x[None]
    v[0, 0] = init_v[None]

@ti.func
def collide_pair(t, i, j):
    imp = ti.Vector([0.0, 0.0])
    x_inc_contrib = ti.Vector([0.0, 0.0])
    if i != j:
        dist = (x[t - 1, i] + dt * v[t - 1, i]) - (x[t - 1, j] + dt * v[t - 1, j])
        dist_norm = dist.norm()
        rela_v = v[t - 1, i] - v[t - 1, j]
        if dist_norm < 2 * radius:
            dir = ti.Vector.normalized(dist, 1e-6)
            projected_v = dir.dot(rela_v)

            if projected_v < 0:
                imp = -(1 + elasticity) * 0.5 * projected_v * dir
                toi = (dist_norm - 2 * radius) / min(
                    -1e-3, projected_v)  # Time of impact
                x_inc_contrib = min(toi - dt, 0) * imp
    x_inc[t, i] += x_inc_contrib
    impulse[t, i] += imp

@ti.kernel
def collide(t: int, global_it: int):
    for i in range(n_balls):
        for j in range(i):
            collide_pair(t, i, j)
    for i in range(n_balls):
        for j in range(i + 1, n_balls):
            collide_pair(t, i, j)

@ti.kernel
def advance(t: int, global_it: int):
    for i in range(n_balls):
        v[t, i] = v[t - 1, i] + impulse[t, i]
        x[t, i] = x[t - 1, i] + dt * v[t, i] + x_inc[t, i]
        

@ti.kernel
def initialize_bkwd():
    x[0, 0] = init_x[None]
    v[0, 0] = init_v[None]

@ti.kernel
def collide_bkwd(t: int, global_it: int):
    for i in range(n_balls):
        for j in range(i):
            collide_pair(t, i, j)
    for i in range(n_balls):
        for j in range(i + 1, n_balls):
            collide_pair(t, i, j)

@ti.kernel
def advance_bkwd(t: int, global_it: int):
    for i in range(n_balls):
        v[t, i] = v[t - 1, i] + impulse[t, i]
        x[t, i] = x[t - 1, i] + dt * v[t, i] + x_inc[t, i]

@ti.kernel
def compute_loss():
    loss[None] = (x[1, target_ball][0] - goal[0])**2 + (x[1, target_ball][1] - goal[1])**2
    
def init_ng():
    count = 0
    for i in range(billiard_layers):
        for j in range(i + 1):
            count += 1
            x[0, count] = [
                i * 2 * radius + 0.5, j * 2 * radius + 0.5 - i * radius * 0.7
            ]

def optimize():
    checkpointer.add_initial_copy_func(load_vals)
    checkpointer.add_initialize_no_grad(init_ng)
    checkpointer.add_initialize(initialize)
    checkpointer.add_initialize_copy(initialize_bkwd)
    checkpointer.add_step(collide)
    checkpointer.add_step(advance)
    checkpointer.add_step_copy(collide_bkwd)
    checkpointer.add_step_copy(advance_bkwd)
    checkpointer.add_loss_func(compute_loss)
    checkpointer.add_evolve_reset_func(registers_evolve)
        
    for iter in range(LEARNING_ITERATIONS):
        registers()
        checkpointer.train_iter(end_cond)

        print('Iter=', iter, 'Loss=', loss[None])
        for d in range(2):
            init_x[None][d] -= learning_rate * init_x.grad[None][d]
            init_v[None][d] -= learning_rate * init_v.grad[None][d]
            
        copy_vals()

if __name__ == '__main__':
    optimize()
