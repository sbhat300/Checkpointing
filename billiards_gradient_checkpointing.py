import taichi as ti
import checkpointing

real = ti.f64
ti.init(default_fp=real, flatten_if=True)

vis_interval = 64
steps = 2000
CHECKPOINTS = 100
assert steps % CHECKPOINTS == 0, 'SUBDIVISIONS SHOULD NOT BE A DECIMAL'
SUB_ITERATIONS = int(steps / CHECKPOINTS)
LEARNING_ITERATIONS = 200

checkpointer = checkpointing.gradient_checkpoint(steps, CHECKPOINTS)

scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(2, dtype=real)

loss = scalar()

init_x = vec()
init_v = vec()

x = vec()
x_inc = vec()
v = vec()
impulse = vec()

billiard_layers = 4
n_balls = 1 + (1 + billiard_layers) * billiard_layers // 2
target_ball = n_balls - 1

goal = [0.9, 0.75]
radius = 0.03
elasticity = 0.8

dt = 0.003
alpha = 0.00000
learning_rate = 0.01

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
def compute_loss():
    loss[None] = (x[SUB_ITERATIONS, target_ball][0] - goal[0])**2 + (x[SUB_ITERATIONS, target_ball][1] - goal[1])**2

@ti.kernel
def initialize():
    x[0, 0] = init_x[None]
    v[0, 0] = init_v[None]
    
def init_ng():
    count = 0
    for i in range(billiard_layers):
        for j in range(i + 1):
            count += 1
            x[0, count] = [
                i * 2 * radius + 0.5, j * 2 * radius + 0.5 - i * radius * 0.7
            ]

def optimize():
    checkpointer.register_loss(loss)
    checkpointer.register_initial(0, (), init_x)
    checkpointer.register_initial(0, (), init_v)
    checkpointer.register_evolving(1, (n_balls,), x, vec)
    checkpointer.register_evolving(1, (n_balls,), x_inc, vec)
    checkpointer.register_evolving(1, (n_balls,), v, vec)
    checkpointer.register_evolving(1, (n_balls,), impulse, vec)
    checkpointer.allocate()
    checkpointer.add_loss_func(compute_loss)
    checkpointer.add_initialize_no_grad(init_ng)
    checkpointer.add_initialize(initialize)
    checkpointer.add_step(collide)
    checkpointer.add_step(advance)
    
    init_x[None] = [0.1, 0.5]
    init_v[None] = [0.3, 0.0]
    
    checkpointer.copy_initials()
    
    for iter in range(LEARNING_ITERATIONS):
        checkpointer.train_iter()

        print('Iter=', iter, 'Loss=', loss[None])
        for d in range(2):
            init_x[None][d] -= learning_rate * init_x.grad[None][d]
            init_v[None][d] -= learning_rate * init_v.grad[None][d]

if __name__ == '__main__':
    optimize()
