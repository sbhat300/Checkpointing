import taichi as ti
import checkpointing
import numpy as np
import os

real = ti.f64
ti.init(arch=ti.cpu, random_seed=0, default_fp=real) 


scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(3, dtype=real)

n = 128
quad_size = 1.0 / n
dt = 4e-2 / n
ITERATIONS = 500
CHECKPOINTS = 25

checkpointer = checkpointing.dynamic_checkpoint(CHECKPOINTS)

LEARNING_ITERATIONS = 100
LEARNING_RATE = 1e-6

spring_Y = 3e4
dashpot_damping = 1e4
drag_damping = 1

ball_radius = 0.3
num_triangles = (n - 1) * (n - 1) * 2

init_v_copy = [0.2, 0, 0.2]
gravity = ti.Vector([0, -9.8, 0])

def copy_vals():
    for i in range(3):
        init_v_copy[i] = initial_v[None][i]
        
def load_vals():
    for i in range(3):
        initial_v[None][i] = init_v_copy[i]

def reset_evolving():
    global x, v
    x = vec()
    v = vec()

def registers_evolve():
    reset_evolving()
    checkpointer.register_evolving(2, (n, n), x, vec)
    checkpointer.register_evolving(2, (n, n), v, vec)

def reset_vars():
    global ball_center, initial_v, loss, outputs
    ball_center = vec()
    initial_v = vec()
    loss = scalar()
    outputs = vec()

def registers():
    reset_vars()
    checkpointer.register_loss(loss)
    checkpointer.register_initial(0, (), initial_v, vec)
    checkpointer.register_constant(1, (1,), ball_center, vec)
    checkpointer.register_constant(2, (n, n), outputs, vec)
    registers_evolve()

spring_offsets = []
for i in range(-2, 3):
    for j in range(-2, 3):
        if (i, j) != (0, 0) and abs(i) + abs(j) <= 2:
            spring_offsets.append(ti.Vector([i, j]))
    
def read_outputs():
    s = ''
    with open('/Users/shreyas/SIGGRAPH_2025/cloth_target.txt', 'r') as f:
        s = f.read()
    s = s.split(';')
    pos = 0
    for i in range(n):
        for j in range(n):
            indiv = s[pos].split(',')
            outputs[i, j] = [float(indiv[0]), float(indiv[1]), float(indiv[2])]
            pos += 1
            
@ti.kernel
def initialize_mass_points():
    for i, j in ti.ndrange(n, n):
        ball_center[0].xyz = 0, 0, 0
        x[0, i, j] = [
            i * quad_size - 0.5 + -0.02, 0.6,
            j * quad_size - 0.5 + 0.03
        ]
        v[0, i, j] = [initial_v[None][0], initial_v[None][1], initial_v[None][2]]
        
       
@ti.kernel
def initialize_mass_points_bkwd():
    for i, j in ti.ndrange(n, n):
        ball_center[0].xyz = 0, 0, 0
        x[0, i, j] = [
            i * quad_size - 0.5 + -0.02, 0.6,
            j * quad_size - 0.5 + 0.03
        ]
        v[0, i, j] = [initial_v[None][0], initial_v[None][1], initial_v[None][2]]
        
@ti.kernel
def vel_upd(s: int, gt: int):
    for i, j in ti.ndrange(n, n):
        force = ti.Vector([0.0, 0.0, 0.0])
        for spring_offset in ti.static(spring_offsets):
            k = i + spring_offset[0]
            l = j + spring_offset[1]
            if 0 <= k < n and 0 <= l < n:
                x_ij = x[s - 1, i, j] - x[s - 1, k, l]
                v_ij = (v[s - 1, i, j] + gravity * dt) - (v[s - 1, k, l] + gravity * dt)
                d = x_ij.normalized()
                #length
                current_dist = x_ij.norm()
                d1 = i - k
                d2 = j - l
                original_dist = quad_size * ti.math.sqrt(d1 * d1 + d2 * d2)
                # Spring force
                force += -spring_Y * d * (current_dist / original_dist - 1)
                # Dashpot damping
                force += -v_ij.dot(d) * d * dashpot_damping * quad_size

        vel = (v[s - 1, i, j] + force * dt + gravity * dt) * ti.exp(-drag_damping * dt)
        offset_to_center = x[s - 1, i, j] - ball_center[0]
        if offset_to_center.norm() <= ball_radius:
            # Velocity projection
            normal = offset_to_center.normalized(1e-5)
            vel -= ti.min(vel.dot(normal), 0) * normal
        v[s, i, j] += vel

@ti.kernel
def pos_upd(s: int, gt: int):
    for i, j in ti.ndrange(n, n):
        x[s, i, j] += x[s - 1, i, j] + dt * v[s, i, j]
        
@ti.kernel
def pos_upd_bkwd(s: int, gt: int):
    for i, j in ti.ndrange(n, n):
        x[s, i, j] += x[s - 1, i, j] + dt * v[s, i, j]
        
@ti.kernel
def vel_upd_bkwd(s: int, gt: int):
    for i, j in ti.ndrange(n, n):
        force = ti.Vector([0.0, 0.0, 0.0])
        for spring_offset in ti.static(spring_offsets):
            k = i + spring_offset[0]
            l = j + spring_offset[1]
            if 0 <= k < n and 0 <= l < n:
                x_ij = x[s - 1, i, j] - x[s - 1, k, l]
                v_ij = (v[s - 1, i, j] + gravity * dt) - (v[s - 1, k, l] + gravity * dt)
                d = x_ij.normalized()
                #length
                current_dist = x_ij.norm()
                d1 = i - k
                d2 = j - l
                original_dist = quad_size * ti.math.sqrt(d1 * d1 + d2 * d2)
                # Spring force
                force += -spring_Y * d * (current_dist / original_dist - 1)
                # Dashpot damping
                force += -v_ij.dot(d) * d * dashpot_damping * quad_size

        vel = (v[s - 1, i, j] + force * dt + gravity * dt) * ti.exp(-drag_damping * dt)
        offset_to_center = x[s - 1, i, j] - ball_center[0]
        if offset_to_center.norm() <= ball_radius:
            # Velocity projection
            normal = offset_to_center.normalized(1e-5)
            vel -= ti.min(vel.dot(normal), 0) * normal
        v[s, i, j] += vel

@ti.kernel
def calc_loss():
    for i, j in ti.ndrange(n, n):
        for k in ti.static(range(3)):
            diff = outputs[i, j][k] - x[1, i, j][k]
            loss[None] += (diff * diff) / (n * n * 3)

def end_cond() -> bool:
    return checkpointer.global_iteration >= ITERATIONS + 1

if __name__ == '__main__':
    checkpointer.add_initialize(initialize_mass_points)
    checkpointer.add_initialize_copy(initialize_mass_points_bkwd)
    checkpointer.add_initialize_no_grad(read_outputs)
    checkpointer.add_initial_copy_func(load_vals)
    checkpointer.add_step(vel_upd)
    checkpointer.add_step(pos_upd)
    checkpointer.add_step_copy(vel_upd_bkwd)
    checkpointer.add_step_copy(pos_upd_bkwd)
    checkpointer.add_loss_func(calc_loss)
    checkpointer.add_evolve_reset_func(registers_evolve)
    
    for l in range(LEARNING_ITERATIONS):
        registers()
        checkpointer.train_iter(end_cond)
            
        initial_v[None][0] -= initial_v.grad[None][0] * LEARNING_RATE
        # initial_v[None][1] -= initial_v.grad[None][1] * scale
        initial_v[None][2] -= initial_v.grad[None][2] * LEARNING_RATE
        print(f'initial v: {initial_v[None][0]}, {initial_v[None][2]}')
        print(f'initial v grads: {initial_v.grad[None][0]},  {initial_v.grad[None][2]}')
        print(f'iter {l}, loss={loss[None]}')
        
        copy_vals()